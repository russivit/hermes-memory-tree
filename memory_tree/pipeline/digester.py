"""Daily Digest Generator — generates per-day digests from global tree nodes."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any, NamedTuple

from memory_tree.config import DIGEST_MAX_WORDS, DIGEST_MODEL
from memory_tree.lifecycle.sealer import Sealer, SealResult
from memory_tree.utils.llm import call_llm

logger = logging.getLogger(__name__)


class DigestResult(NamedTuple):
    """Result of a digest generation.

    Attributes:
        date: The UTC date of the digest.
        summary: Generated digest summary text.
        entity_count: Number of unique entities found.
        top_entities: Up to 10 top entities with hotness.
        emotional_tone: Optional emotional tone label.
    """
    date: str
    summary: str
    entity_count: int
    top_entities: list[dict[str, Any]]
    emotional_tone: str | None


class Digester:
    """Generates daily and weekly digests from global tree data.

    Uses the Sealer for LLM-based summarization when available,
    with a fallback to simple concatenation.
    """

    def __init__(self, conn: sqlite3.Connection,
                 sealer: Sealer | None = None) -> None:
        self._conn = conn
        self._sealer = sealer

    def generate_digest(self, date: str) -> DigestResult | None:
        """Generate a daily digest for *date*.

        Workflow:
        1. Get the global node for the date.
        2. Collect all chunk content from chunk_ids.
        3. Get entity stats for the day.
        4. Run LLM summarization (or fallback concatenation).
        5. Insert into daily_digests table.
        """
        # 1. Get global node
        nid = f"global::{date}"
        row = self._conn.execute(
            "SELECT * FROM global_tree WHERE node_id = ?", (nid,)
        ).fetchone()
        if row is None:
            logger.warning("No global node found for date %s", date)
            return None

        node = dict(row)
        chunk_ids: list[str] = json.loads(node.get("chunk_ids", "[]"))
        if not chunk_ids:
            logger.warning("No chunks for date %s", date)
            return None

        # 2. Collect chunk content
        texts: list[str] = []
        for cid in chunk_ids[:50]:
            chunk_row = self._conn.execute(
                "SELECT content FROM chunks WHERE chunk_id = ?", (cid,)
            ).fetchone()
            if chunk_row and chunk_row["content"]:
                texts.append(chunk_row["content"])

        if not texts:
            logger.warning("No chunk content found for date %s", date)
            return None

        # 3. Get entity stats
        top_entities = self._merge_entity_stats(date)

        # 4. Generate summary
        summary = self._summarize(date, texts, top_entities)
        emotional_tone = self._detect_tone(summary)

        # 5. Insert into daily_digests
        self._conn.execute(
            """INSERT OR REPLACE INTO daily_digests
               (date, summary, node_count, entity_count, top_entities,
                emotional_tone, generated_at)
               VALUES (?, ?, ?, ?, ?, ?, datetime('now'))""",
            (
                date,
                summary,
                len(chunk_ids),
                len(top_entities),
                json.dumps(top_entities),
                emotional_tone,
            ),
        )
        self._conn.commit()

        # 6. Optionally seal the global node
        if node.get("is_sealed", 0) == 0:
            self._conn.execute(
                """UPDATE global_tree SET is_sealed = 1,
                   sealed_at = datetime('now'), digest_text = ?
                   WHERE node_id = ?""",
                (summary[:500], nid),
            )
            self._conn.commit()

        return DigestResult(
            date=date,
            summary=summary,
            entity_count=len(top_entities),
            top_entities=top_entities,
            emotional_tone=emotional_tone,
        )

    def generate_weekly_digest(self, end_date: str) -> DigestResult | None:
        """Generate a weekly digest from up to 7 daily digests."""
        try:
            end = datetime.strptime(end_date, "%Y-%m-%d")
        except ValueError:
            logger.error("Invalid date format: %s", end_date)
            return None

        rows = self._conn.execute(
            """SELECT * FROM daily_digests
               WHERE date <= ?
               ORDER BY date DESC LIMIT 7""",
            (end_date,),
        ).fetchall()

        if not rows:
            logger.warning("No daily digests found for week ending %s", end_date)
            return None

        digests = [dict(r) for r in rows]

        summaries = [d["summary"] for d in digests if d.get("summary")]
        merged = " ".join(summaries)

        all_entities: dict[str, float] = {}
        for d in digests:
            ents = json.loads(d.get("top_entities", "[]"))
            for ent in ents:
                name = ent.get("name", "unknown")
                hot = ent.get("hotness", 0)
                if name not in all_entities or hot > all_entities[name]:
                    all_entities[name] = hot

        sorted_entities = sorted(
            all_entities.items(), key=lambda x: x[1], reverse=True
        )[:10]
        top_entities = [
            {"name": name, "hotness": hot}
            for name, hot in sorted_entities
        ]

        if self._sealer:
            result = self._sealer.summarize(summaries)
            weekly_summary = result.summary
        else:
            weekly_summary = merged[:DIGEST_MAX_WORDS * 5]

        emotional_tone = self._detect_tone(weekly_summary)

        self._conn.execute(
            """INSERT OR REPLACE INTO daily_digests
               (date, summary, node_count, entity_count, top_entities,
                emotional_tone, generated_at)
               VALUES (?, ?, ?, ?, ?, ?, datetime('now'))""",
            (
                f"weekly::{end_date}",
                weekly_summary,
                len(digests),
                len(top_entities),
                json.dumps(top_entities),
                emotional_tone,
            ),
        )
        self._conn.commit()

        return DigestResult(
            date=f"weekly::{end_date}",
            summary=weekly_summary,
            entity_count=len(top_entities),
            top_entities=top_entities,
            emotional_tone=emotional_tone,
        )

    def _merge_entity_stats(self, date: str) -> list[dict[str, Any]]:
        """Get top entities mentioned on *date*."""
        rows = self._conn.execute(
            """SELECT e.entity_name, e.entity_type, e.hotness_score,
                      COUNT(ce.chunk_id) as mention_count
               FROM entities e
               JOIN chunk_entities ce ON e.entity_id = ce.entity_id
               JOIN chunks c ON ce.chunk_id = c.chunk_id
               WHERE c.created_at LIKE ?
               GROUP BY e.entity_id
               ORDER BY mention_count DESC
               LIMIT 10""",
            (f"{date}%",),
        ).fetchall()

        result: list[dict[str, Any]] = []
        for r in rows:
            result.append({
                "name": r["entity_name"],
                "type": r["entity_type"],
                "hotness": r["hotness_score"],
                "mentions": r["mention_count"],
            })
        return result

    def _summarize(
        self,
        date: str,
        texts: list[str],
        entities: list[dict[str, Any]],
    ) -> str:
        """Generate summary using Sealer, LLM, or fallback."""
        if self._sealer:
            try:
                result = self._sealer.summarize(texts)
                return result.summary
            except Exception as exc:
                logger.warning("Sealer summarization failed: %s", exc)

        entity_text = ", ".join(
            f'{e["name"]}({e["type"]})' for e in entities[:5]
        )

        combined = "\n\n".join(texts[:10])
        prompt_text = (
            f"Summarize the key events and topics from {date}.\n"
            f"Chunks: {combined[:5000]}\n"
            f"Entities: {entity_text}\n"
            f"Provide a concise digest in {DIGEST_MAX_WORDS} words."
        )

        result = call_llm(
            [{"role": "user", "content": prompt_text}],
            model=DIGEST_MODEL,
            max_tokens=DIGEST_MAX_WORDS,
            timeout=30,
        )
        if result:
            return result

        total = " ".join(texts)
        words = total.split()
        return " ".join(words[:DIGEST_MAX_WORDS])

    def _detect_tone(self, text: str) -> str | None:
        """Detect basic emotional tone from text using keywords."""
        if not text:
            return None
        text_lower = text.lower()
        positive_words = ["success", "great", "good", "progress", "achieved",
                         "improved", "positive", "excellent", "breakthrough"]
        negative_words = ["fail", "error", "problem", "issue", "bug",
                         "critical", "urgent", "broken", "crash", "down"]

        pos_count = sum(1 for w in positive_words if w in text_lower)
        neg_count = sum(1 for w in negative_words if w in text_lower)

        if pos_count > neg_count:
            return "positive"
        elif neg_count > pos_count:
            return "negative"
        return "neutral"
