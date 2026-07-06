"""Semantic search across all Memory Tree sources.

Primary: cosine similarity on embedding vectors (OpenRouter API).
Fallback: keyword search (FTS5 for ASCII, LIKE for non-ASCII).

Supports any language — Russian, English, mixed — without stemming.
"""

from __future__ import annotations

import sqlite3
import time
from typing import NamedTuple

from memory_tree.utils.embeddings import (
    embed_query,
    deserialize_embedding,
    cosine_similarity,
    is_available as embeddings_available,
)


class SearchHit(NamedTuple):
    """A single search result hit."""
    chunk_id: str
    content: str
    score: float
    source_id: str
    bucket_id: str | None
    summary: str | None
    created_at: str


class SearchResult(NamedTuple):
    """Result of a search query."""
    total: int
    results: list[SearchHit]
    time_ms: float
    method: str  # 'semantic' or 'keyword'


class MemorySearch:
    """Semantic search across all Memory Tree sources.

    Uses embedding vectors for cross-lingual semantic similarity.
    Falls back to keyword search (LIKE/FTS5) when embeddings are
    unavailable or no API key is configured.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def search(
        self,
        query: str,
        limit: int = 20,
        source_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> SearchResult:
        """Unified semantic search.

        Args:
            query: Search query in any language.
            limit: Max results to return (default 20).
            source_ids: Optional list of source_id strings to filter by.
            min_score: Minimum similarity threshold (default 0.0).

        Returns:
            SearchResult with hits and timing.
        """
        start = time.perf_counter()

        if not query or not query.strip():
            return SearchResult(total=0, results=[], time_ms=0.0, method="keyword")

        if embeddings_available():
            result = self._search_semantic_or_fallback(query, limit, source_ids, min_score)
            elapsed = (time.perf_counter() - start) * 1000
            return SearchResult(
                total=result["total"],
                results=result["results"],
                time_ms=round(elapsed, 2),
                method="semantic",
            )

        # Fallback to keyword search
        result = self._search_keyword(query, limit, source_ids, min_score)
        elapsed = (time.perf_counter() - start) * 1000
        return SearchResult(
            total=result["total"],
            results=result["results"],
            time_ms=round(elapsed, 2),
            method="keyword",
        )

    def _search_semantic(
        self,
        query: str,
        limit: int,
        source_ids: list[str] | None,
        min_score: float,
    ) -> dict:
        """Semantic search via embedding cosine similarity."""
        query_vec = embed_query(query)
        if query_vec is None:
            return {"total": 0, "results": []}

        # Build source filter SQL
        if source_ids:
            placeholders = ",".join("?" for _ in source_ids)
            sql = f"""
                SELECT c.chunk_id, c.content, c.source_id, c.created_at,
                       b.bucket_id, b.summary_text,
                       ce.embedding
                FROM chunks c
                LEFT JOIN chunk_embeddings ce ON c.chunk_id = ce.chunk_id
                LEFT JOIN leaves l ON l.chunk_id = c.chunk_id
                LEFT JOIN buckets b ON b.bucket_id = l.bucket_id
                WHERE c.source_id IN ({placeholders})
            """
            params = list(source_ids)
        else:
            sql = """
                SELECT c.chunk_id, c.content, c.source_id, c.created_at,
                       b.bucket_id, b.summary_text,
                       ce.embedding
                FROM chunks c
                LEFT JOIN chunk_embeddings ce ON c.chunk_id = ce.chunk_id
                LEFT JOIN leaves l ON l.chunk_id = c.chunk_id
                LEFT JOIN buckets b ON b.bucket_id = l.bucket_id
            """
            params = []

        rows = self._conn.execute(sql, params).fetchall()

        # Compute cosine similarity for all rows
        scored: list[tuple[float, dict]] = []
        for r in rows:
            emb = r["embedding"]
            if emb is None:
                continue  # no embedding for this chunk
            try:
                vec = deserialize_embedding(emb)
            except Exception:
                continue
            sim = cosine_similarity(query_vec, vec)
            if sim >= min_score:
                scored.append((sim, dict(r)))

        # Sort by similarity descending, take top-N
        scored.sort(key=lambda x: -x[0])
        top = scored[:limit]

        results = []
        for sim, r in top:
            results.append(SearchHit(
                chunk_id=r["chunk_id"],
                content=r["content"],
                score=round(sim, 4),
                source_id=r["source_id"],
                bucket_id=r["bucket_id"],
                summary=r["summary_text"],
                created_at=r["created_at"],
            ))

        return {"total": len(results), "results": results}

    def _search_semantic_or_fallback(
        self,
        query: str,
        limit: int,
        source_ids: list[str] | None,
        min_score: float,
    ) -> dict:
        """Try semantic search. If no embeddings exist, fall back to keyword."""
        result = self._search_semantic(query, limit, source_ids, min_score)
        if result["total"] == 0:
            count = self._conn.execute(
                "SELECT COUNT(*) as c FROM chunk_embeddings"
            ).fetchone()["c"]
            if count == 0:
                return self._search_keyword(query, limit, source_ids, min_score)
        return result

    def _search_keyword(
        self,
        query: str,
        limit: int,
        source_ids: list[str] | None,
        min_score: float,
    ) -> dict:
        """Fallback keyword search (LIKE-based, any language)."""
        words = query.lower().split()[:5]
        conditions = []
        params: list = []
        for w in words:
            w = "".join(c for c in w if c.isalnum() or c in " -_")
            if w:
                conditions.append("c.content LIKE ?")
                params.append(f"%{w}%")

        if not conditions:
            return {"total": 0, "results": []}

        where = " AND ".join(conditions)
        sql = f"""
            SELECT c.chunk_id, c.content, c.source_id, c.created_at,
                   b.bucket_id, b.summary_text,
                   0.5 AS score
            FROM chunks c
            LEFT JOIN leaves l ON l.chunk_id = c.chunk_id
            LEFT JOIN buckets b ON b.bucket_id = l.bucket_id
            WHERE {where}
        """

        if source_ids:
            placeholders = ",".join("?" for _ in source_ids)
            sql += f" AND c.source_id IN ({placeholders})"
            params.extend(source_ids)

        sql += " ORDER BY c.created_at DESC LIMIT ?"
        params.append(limit)

        rows = self._conn.execute(sql, params).fetchall()

        results = []
        for r in rows:
            results.append(SearchHit(
                chunk_id=r["chunk_id"],
                content=r["content"],
                score=r["score"],
                source_id=r["source_id"],
                bucket_id=r["bucket_id"],
                summary=r["summary_text"],
                created_at=r["created_at"],
            ))

        return {"total": len(results), "results": results}

    def search_by_source(self, source_id: str, limit: int = 50) -> list[dict]:
        """Get all chunks from a specific source."""
        rows = self._conn.execute(
            """SELECT chunk_id, content, canonicalized, token_count,
                      score_fast, seq_index, created_at
               FROM chunks
               WHERE source_id = ?
               ORDER BY seq_index ASC
               LIMIT ?""",
            (source_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_by_entity(self, entity_name: str, limit: int = 20) -> list[dict]:
        """Get chunks associated with a named entity."""
        rows = self._conn.execute(
            """SELECT c.chunk_id, c.content, c.canonicalized,
                      c.source_id, c.token_count, c.score_fast,
                      c.seq_index, c.language, c.created_at,
                      ce.confidence
               FROM chunks c
               JOIN chunk_entities ce ON c.chunk_id = ce.chunk_id
               JOIN entities e ON e.entity_id = ce.entity_id
               WHERE e.entity_name = ?
               ORDER BY ce.confidence DESC, c.created_at DESC
               LIMIT ?""",
            (entity_name, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_by_date_range(
        self,
        start: str,
        end: str,
        limit: int = 50,
    ) -> list[dict]:
        """Get chunks created within a date range."""
        rows = self._conn.execute(
            """SELECT chunk_id, content, canonicalized, source_id,
                      token_count, score_fast, seq_index, language,
                      created_at
               FROM chunks
               WHERE date(created_at) >= ? AND date(created_at) <= ?
               ORDER BY created_at DESC
               LIMIT ?""",
            (start, end, limit),
        ).fetchall()
        return [dict(r) for r in rows]
