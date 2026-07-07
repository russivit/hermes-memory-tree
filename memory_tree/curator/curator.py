"""Curator agent for Memory Tree — deduplication, consolidation, and stale cleanup."""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any

from memory_tree.config import (
    CURATOR_INTERVAL_HOURS,
    HOTNESS_PRUNE_THRESHOLD,
)
from memory_tree.utils.hash import content_hash
from memory_tree.utils.time_utils import now_utc

logger = logging.getLogger(__name__)


# ── Jaccard similarity helper ─────────────────────────────────────────────


def _tokenize(text: str) -> set[str]:
    """Split text into lowercase word tokens (no punctuation)."""
    return set(re.findall(r"[a-zA-Zа-яА-Я0-9_\-]+", text.lower()))


def _jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity of two texts (intersection / union of word tokens)."""
    tokens_a = _tokenize(a)
    tokens_b = _tokenize(b)
    if not tokens_a and not tokens_b:
        return 1.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union > 0 else 0.0


# ── CuratorAgent ──────────────────────────────────────────────────────────


class CuratorAgent:
    """Curator agent for deduplication, consolidation, and stale cleanup.

    Args:
        conn: SQLite database connection.
    """

    def __init__(self, conn) -> None:
        self._conn = conn

    # ── Duplicate detection ────────────────────────────────────────────

    def find_duplicate_chunks(
        self, min_similarity: float = 0.85
    ) -> list[dict[str, Any]]:
        """Find duplicate / near-duplicate chunks.

        Two-step detection:
          1. Exact SHA-256 hash matching (perfect duplicates).
          2. Jaccard similarity on remaining chunks (near duplicates).

        Args:
            min_similarity: Minimum Jaccard similarity to consider a match.

        Returns:
            List of {chunk_id_a, chunk_id_b, similarity, method} dicts.
        """
        rows = self._conn.execute(
            "SELECT chunk_id, content FROM chunks ORDER BY chunk_id"
        ).fetchall()

        pairs: list[dict[str, Any]] = []
        seen: set[str] = set()

        # Step 1: Exact SHA-256 hash matching
        hash_map: dict[str, list[str]] = {}
        for r in rows:
            h = content_hash(r["content"])
            hash_map.setdefault(h, []).append(r["chunk_id"])

        for h, cids in hash_map.items():
            if len(cids) >= 2:
                for i in range(1, len(cids)):
                    pair_key = f"{cids[0]}::{cids[i]}"
                    if pair_key not in seen:
                        seen.add(pair_key)
                        pairs.append({
                            "chunk_id_a": cids[0],
                            "chunk_id_b": cids[i],
                            "similarity": 1.0,
                            "method": "sha256",
                        })

        # Step 2: Jaccard similarity on remaining (unmatched) chunks
        content_map = {r["chunk_id"]: r["content"] for r in rows}
        matched_ids: set[str] = set()
        for p in pairs:
            matched_ids.add(p["chunk_id_a"])
            matched_ids.add(p["chunk_id_b"])

        remaining = [c for c in rows if c["chunk_id"] not in matched_ids]
        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                cid_a = remaining[i]["chunk_id"]
                cid_b = remaining[j]["chunk_id"]
                sim = _jaccard_similarity(
                    content_map[cid_a], content_map[cid_b]
                )
                if sim >= min_similarity:
                    pair_key = f"{cid_a}::{cid_b}"
                    if pair_key not in seen:
                        seen.add(pair_key)
                        pairs.append({
                            "chunk_id_a": cid_a,
                            "chunk_id_b": cid_b,
                            "similarity": round(sim, 4),
                            "method": "jaccard",
                        })

        return pairs

    # ── Consolidation ──────────────────────────────────────────────────

    def consolidate_duplicates(
        self, dedup_pairs: list[dict[str, Any]]
    ) -> int:
        """Consolidate duplicate chunks.

        For each pair, the survivor (chunk_id_a) keeps all chunk_entities
        while the duplicate (chunk_id_b) leaves are marked 'dropped'.

        Args:
            dedup_pairs: List of pairs from find_duplicate_chunks().

        Returns:
            Number of successfully consolidated pairs.
        """
        count = 0
        now = now_utc()
        for pair in dedup_pairs:
            cid_a = pair["chunk_id_a"]
            cid_b = pair["chunk_id_b"]

            # Merge chunk_entities from b -> a
            self._conn.execute(
                """INSERT OR IGNORE INTO chunk_entities (chunk_id, entity_id, confidence, extracted_at)
                   SELECT ?, entity_id, confidence, ?
                   FROM chunk_entities WHERE chunk_id = ?""",
                (cid_a, now, cid_b),
            )

            # Drop leaves from b
            self._conn.execute(
                "UPDATE leaves SET state = 'dropped', updated_at = ? WHERE chunk_id = ?",
                (now, cid_b),
            )

            # Add provenance records
            try:
                self._conn.execute(
                    """INSERT INTO provenance (chunk_id, source_id, operation, parent_id, details, created_at)
                       SELECT ?, source_id, 'consolidated', ?, ?, ? FROM chunks WHERE chunk_id = ?""",
                    (cid_b, cid_a, f'{{"method":"{pair["method"]}"}}', now, cid_b),
                )
            except Exception:
                pass  # provenance table may not exist

            count += 1

        self._conn.commit()
        return count

    # ── Stale entity management ────────────────────────────────────────

    def find_stale_entities(
        self, days_threshold: int = 7
    ) -> list[dict[str, Any]]:
        """Find stale entities (below prune threshold or not mentioned recently).

        Args:
            days_threshold: Days since last mention for an entity to be stale.

        Returns:
            List of {entity_id, entity_name, hotness_score, days_since_mention} dicts.
        """
        rows = self._conn.execute(
            """SELECT entity_id, entity_name, hotness_score,
                      julianday('now') - julianday(last_mentioned) AS days_since
               FROM entities
               WHERE hotness_score < ?
                  OR (last_mentioned IS NOT NULL
                      AND julianday('now') - julianday(last_mentioned) > ?)
               ORDER BY hotness_score ASC""",
            (HOTNESS_PRUNE_THRESHOLD, days_threshold),
        ).fetchall()

        return [
            {
                "entity_id": r["entity_id"],
                "entity_name": r["entity_name"],
                "hotness_score": r["hotness_score"],
                "days_since_mention": round(r["days_since"], 1) if r["days_since"] else 0.0,
            }
            for r in rows
        ]

    def consolidate_stale_entities(
        self, stale_list: list[dict[str, Any]]
    ) -> int:
        """Remove stale entities.

        Delegates to HotnessTracker-style pruning by removing entities
        below the prune threshold.

        Args:
            stale_list: List from find_stale_entities().

        Returns:
            Number of entities pruned.
        """
        pruned = 0
        for item in stale_list:
            if item["hotness_score"] < HOTNESS_PRUNE_THRESHOLD:
                self._conn.execute(
                    "DELETE FROM entities WHERE entity_id = ?",
                    (item["entity_id"],),
                )
                pruned += 1

        self._conn.commit()
        return pruned

    # ── Full curation cycle ────────────────────────────────────────────

    def run_curation_cycle(
        self, consolidate: bool = True
    ) -> dict[str, Any]:
        """Run a full curation cycle.

        Steps:
          1. Find duplicate chunks.
          2. Optionally consolidate them.
          3. Find stale entities.
          4. Prune stale entities.

        Args:
            consolidate: Whether to actually consolidate duplicates.

        Returns:
            Stats dict with counts and duration.
        """
        start = time.perf_counter()

        duplicates = self.find_duplicate_chunks()
        duplicates_found = len(duplicates)
        consolidated = 0
        if consolidate and duplicates:
            consolidated = self.consolidate_duplicates(duplicates)

        stale = self.find_stale_entities()
        stale_found = len(stale)
        pruned = 0
        if stale:
            pruned = self.consolidate_stale_entities(stale)

        elapsed = (time.perf_counter() - start) * 1000

        logger.info(
            "Curation cycle: %d duplicates found, %d consolidated, "
            "%d stale found, %d pruned in %.1fms",
            duplicates_found, consolidated, stale_found, pruned, elapsed,
        )

        return {
            "duplicates_found": duplicates_found,
            "consolidated": consolidated,
            "stale_found": stale_found,
            "pruned": pruned,
            "duration_ms": round(elapsed, 1),
        }
