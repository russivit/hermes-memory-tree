"""RAG context builder — assemble context from search results."""

from __future__ import annotations

import sqlite3
import time
from typing import NamedTuple

from memory_tree.retrieval.search import MemorySearch, SearchHit


class ContextResult(NamedTuple):
    """Result of building a context."""
    context: str
    sources: list[str]
    token_count: int
    time_ms: float


def _estimate_tokens(text: str) -> int:
    """Rough token estimate using len//4 with minimum of 1.

    Args:
        text: Text to estimate.

    Returns:
        Estimated token count.
    """
    return max(1, len(text) // 4)


class ContextBuilder:
    """Build RAG context for inference from Memory Tree data.

    Uses MemorySearch to find relevant chunks, prioritises bucket summaries
    over raw chunks, and truncates to max_tokens. No LLM calls — pure
    aggregation.

    Attributes:
        _conn: Database connection.
        _search: MemorySearch instance.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._search = MemorySearch(conn)

    def build_context(
        self,
        query: str,
        max_tokens: int = 4000,
    ) -> ContextResult:
        """Build a RAG context from search results.

        1. Search for relevant chunks.
        2. For each hit, try to get the bucket summary (if sealed).
        3. Priority: sealed summaries > raw chunks.
        4. Truncate to max_tokens.
        5. Format as concatenated text with separators.

        Args:
            query: Search query.
            max_tokens: Maximum token count (default 4000).

        Returns:
            ContextResult with assembled context and source list.
        """
        start = time.perf_counter()

        search_result = self._search.search(query, limit=20)

        if search_result.total == 0:
            elapsed = (time.perf_counter() - start) * 1000
            return ContextResult(
                context="",
                sources=[],
                token_count=0,
                time_ms=round(elapsed, 2),
            )

        parts: list[str] = []
        sources: list[str] = []
        total_tokens = 0

        for hit in search_result.results:
            # Check if we have a sealed summary
            if hit.summary:
                text = f"[SUMMARY: {hit.summary}]"
                tokens = _estimate_tokens(text)
                if total_tokens + tokens > max_tokens:
                    break
                parts.append(text)
                sources.append(hit.chunk_id)
                total_tokens += tokens
                continue

            # Use raw chunk content
            text = f"[CHUNK: {hit.content}]"
            tokens = _estimate_tokens(text)
            if total_tokens + tokens > max_tokens:
                break
            parts.append(text)
            sources.append(hit.chunk_id)
            total_tokens += tokens

        elapsed = (time.perf_counter() - start) * 1000

        return ContextResult(
            context="\n\n---\n\n".join(parts),
            sources=sources,
            token_count=total_tokens,
            time_ms=round(elapsed, 2),
        )

    def build_daily_context(self, date: str) -> str | None:
        """Get context from a daily digest.

        Args:
            date: Date string (YYYY-MM-DD).

        Returns:
            Digest summary text, or None if not available.
        """
        row = self._conn.execute(
            """SELECT summary FROM daily_digests WHERE date = ?""",
            (date,),
        ).fetchone()
        if row is None:
            # Try global_tree summary
            row = self._conn.execute(
                """SELECT digest_text FROM global_tree WHERE date = ?""",
                (date,),
            ).fetchone()
        if row is None:
            return None
        text = row[0]
        return text if text else None

    def build_topic_context(
        self,
        entity_name: str,
        max_tokens: int = 2000,
    ) -> str | None:
        """Get context about an entity from its topic tree.

        Args:
            entity_name: Entity name.
            max_tokens: Maximum token count (default 2000).

        Returns:
            Context string, or None if no topic tree exists.
        """
        # Get topic tree root bucket
        row = self._conn.execute(
            """SELECT tt.root_bucket, e.hotness_score
               FROM topic_trees tt
               JOIN entities e ON e.entity_name = tt.entity_name
               WHERE tt.entity_name = ?""",
            (entity_name,),
        ).fetchone()
        if row is None:
            return None

        parts: list[str] = []
        total_tokens = 0

        # Add root bucket summary if available
        if row["root_bucket"]:
            bucket = self._conn.execute(
                "SELECT summary_text FROM buckets WHERE bucket_id = ?",
                (row["root_bucket"],),
            ).fetchone()
            if bucket and bucket["summary_text"]:
                summary_text = f"[TOPIC SUMMARY: {entity_name}] {bucket['summary_text']}"
                total_tokens += _estimate_tokens(summary_text)
                parts.append(summary_text)

        # Add chunks from the topic tree
        chunk_rows = self._conn.execute(
            """SELECT c.content
               FROM chunks c
               JOIN chunk_entities ce ON c.chunk_id = ce.chunk_id
               JOIN entities e ON e.entity_id = ce.entity_id
               WHERE e.entity_name = ?
               ORDER BY ce.confidence DESC
               LIMIT 20""",
            (entity_name,),
        ).fetchall()

        for r in chunk_rows:
            text = f"[CHUNK: {r['content']}]"
            tokens = _estimate_tokens(text)
            if total_tokens + tokens > max_tokens:
                break
            parts.append(text)
            total_tokens += tokens

        if not parts:
            return None

        return "\n\n---\n\n".join(parts)
