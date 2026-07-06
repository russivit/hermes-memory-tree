"""Direct chunk fetch — retrieve chunks by ID, source, or bucket."""

from __future__ import annotations

import sqlite3
from typing import NamedTuple


class ChunkData(NamedTuple):
    """Raw chunk data from the chunks table."""
    chunk_id: str
    content: str
    canonicalized: str
    source_id: str
    seq_index: int
    token_count: int
    score_fast: float
    language: str
    created_at: str


class ChunkFetcher:
    """Direct access to chunks by ID, source, or bucket.

    Provides simple fetch methods without scoring or ranking.

    Attributes:
        _conn: Database connection.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def fetch(self, chunk_id: str) -> ChunkData | None:
        """Fetch a single chunk by its ID.

        Args:
            chunk_id: Chunk identifier.

        Returns:
            ChunkData, or None if not found.
        """
        row = self._conn.execute(
            """SELECT * FROM chunks WHERE chunk_id = ?""",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_data(row)

    def fetch_many(self, chunk_ids: list[str]) -> list[ChunkData]:
        """Fetch multiple chunks by their IDs.

        Args:
            chunk_ids: List of chunk identifiers.

        Returns:
            List of ChunkData in the order requested.
        """
        if not chunk_ids:
            return []

        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self._conn.execute(
            f"""SELECT * FROM chunks WHERE chunk_id IN ({placeholders})""",
            chunk_ids,
        ).fetchall()

        # Return in the order requested
        lookup = {r["chunk_id"]: r for r in rows}
        result = []
        for cid in chunk_ids:
            row = lookup.get(cid)
            if row is not None:
                result.append(self._row_to_data(row))
        return result

    def fetch_by_source(self, source_id: str) -> list[ChunkData]:
        """Fetch all chunks from a source, ordered by seq_index.

        Args:
            source_id: Source identifier.

        Returns:
            List of ChunkData ordered by seq_index.
        """
        rows = self._conn.execute(
            """SELECT * FROM chunks
               WHERE source_id = ?
               ORDER BY seq_index ASC""",
            (source_id,),
        ).fetchall()
        return [self._row_to_data(r) for r in rows]

    def fetch_by_bucket(self, bucket_id: str) -> list[ChunkData]:
        """Fetch all chunks in a bucket, ordered by bucket_seq.

        Args:
            bucket_id: Bucket identifier.

        Returns:
            List of ChunkData ordered by bucket_seq.
        """
        rows = self._conn.execute(
            """SELECT c.* FROM chunks c
               JOIN leaves l ON c.chunk_id = l.chunk_id
               WHERE l.bucket_id = ?
               ORDER BY l.bucket_seq ASC""",
            (bucket_id,),
        ).fetchall()
        return [self._row_to_data(r) for r in rows]

    @staticmethod
    def _row_to_data(row: sqlite3.Row) -> ChunkData:
        """Convert a DB row to ChunkData.

        Args:
            row: Database row from chunks table.

        Returns:
            ChunkData instance.
        """
        return ChunkData(
            chunk_id=row["chunk_id"],
            content=row["content"],
            canonicalized=row["canonicalized"],
            source_id=row["source_id"],
            seq_index=row["seq_index"],
            token_count=row["token_count"],
            score_fast=float(row["score_fast"]),
            language=row["language"],
            created_at=row["created_at"],
        )
