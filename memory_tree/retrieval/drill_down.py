"""Source tree drill-down navigation: traverse L2 → L1 → L0 hierarchy."""

from __future__ import annotations

import sqlite3
from typing import NamedTuple


class BucketInfo(NamedTuple):
    """Information about a bucket in the tree."""
    bucket_id: str
    level: int
    summary: str | None
    leaf_count: int
    is_sealed: bool
    seq: int


class TreeInfo(NamedTuple):
    """Information about a source tree."""
    source_id: str
    depth: int
    leaf_count: int
    root_bucket: str | None
    buckets: list[BucketInfo]


class LevelInfo(NamedTuple):
    """Information about a bucket level."""
    bucket_id: str
    level: int
    summary: str | None
    leaf_count: int
    is_sealed: bool


class Leaf(NamedTuple):
    """A leaf in a bucket."""
    leaf_id: str
    chunk_id: str
    state: str
    bucket_seq: int | None
    content: str
    created_at: str


class ProvenanceStep(NamedTuple):
    """A step in a provenance chain."""
    id: int
    chunk_id: str
    source_id: str
    operation: str
    parent_id: str | None
    details: str
    created_at: str


class DrillDown:
    """Source tree navigation: traverse L2 → L1 → L0 hierarchy.

    Provides methods to explore source trees, get bucket contents,
    traverse bucket chains, and look up provenance records.

    Attributes:
        _conn: Database connection.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def get_tree(self, source_id: str) -> TreeInfo | None:
        """Get the full tree structure for a source.

        Args:
            source_id: Source identifier.

        Returns:
            TreeInfo with hierarchy, or None if source has no tree.
        """
        row = self._conn.execute(
            """SELECT * FROM source_trees WHERE source_id = ?""",
            (source_id,),
        ).fetchone()
        if row is None:
            return None

        # Get all buckets for this tree
        source = self._conn.execute(
            "SELECT * FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        if source is None:
            return None

        bucket_rows = self._conn.execute(
            """SELECT bucket_id, level, summary_text, leaf_count,
                      is_sealed, seq
               FROM buckets
               WHERE tree_kind = 'source' AND tree_key = ?
               ORDER BY level DESC, seq ASC""",
            (source_id,),
        ).fetchall()

        buckets = [
            BucketInfo(
                bucket_id=r["bucket_id"],
                level=r["level"],
                summary=r["summary_text"],
                leaf_count=r["leaf_count"],
                is_sealed=bool(r["is_sealed"]),
                seq=r["seq"],
            )
            for r in bucket_rows
        ]

        return TreeInfo(
            source_id=source_id,
            depth=row["depth"],
            leaf_count=row["leaf_count"],
            root_bucket=row["root_bucket"],
            buckets=buckets,
        )

    def get_level(self, bucket_id: str) -> LevelInfo | None:
        """Get information about a specific bucket level.

        Args:
            bucket_id: Bucket identifier.

        Returns:
            LevelInfo, or None if bucket not found.
        """
        row = self._conn.execute(
            """SELECT * FROM buckets WHERE bucket_id = ?""",
            (bucket_id,),
        ).fetchone()
        if row is None:
            return None

        return LevelInfo(
            bucket_id=row["bucket_id"],
            level=row["level"],
            summary=row["summary_text"],
            leaf_count=row["leaf_count"],
            is_sealed=bool(row["is_sealed"]),
        )

    def get_leaves(self, bucket_id: str) -> list[Leaf]:
        """Get all leaves in a bucket.

        Args:
            bucket_id: Bucket identifier.

        Returns:
            List of Leaf named tuples.
        """
        rows = self._conn.execute(
            """SELECT l.leaf_id, l.chunk_id, l.state, l.bucket_seq,
                      c.content, l.created_at
               FROM leaves l
               JOIN chunks c ON c.chunk_id = l.chunk_id
               WHERE l.bucket_id = ?
               ORDER BY l.bucket_seq ASC""",
            (bucket_id,),
        ).fetchall()
        return [
            Leaf(
                leaf_id=r["leaf_id"],
                chunk_id=r["chunk_id"],
                state=r["state"],
                bucket_seq=r["bucket_seq"],
                content=r["content"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_bucket_chain(self, source_id: str) -> list[BucketInfo]:
        """Get the source tree bucket hierarchy.

        Returns root → children → ... → leaves ordering.

        Args:
            source_id: Source identifier.

        Returns:
            List of BucketInfo from root to leaves.
        """
        bucket_rows = self._conn.execute(
            """SELECT bucket_id, level, summary_text, leaf_count,
                      is_sealed, seq
               FROM buckets
               WHERE tree_kind = 'source' AND tree_key = ?
               ORDER BY level DESC, seq ASC""",
            (source_id,),
        ).fetchall()
        return [
            BucketInfo(
                bucket_id=r["bucket_id"],
                level=r["level"],
                summary=r["summary_text"],
                leaf_count=r["leaf_count"],
                is_sealed=bool(r["is_sealed"]),
                seq=r["seq"],
            )
            for r in bucket_rows
        ]

    def get_provenance(self, chunk_id: str) -> list[ProvenanceStep]:
        """Get all provenance operations for a chunk.

        Args:
            chunk_id: Chunk identifier.

        Returns:
            List of ProvenanceStep from oldest to newest.
        """
        rows = self._conn.execute(
            """SELECT * FROM provenance
               WHERE chunk_id = ?
               ORDER BY created_at ASC, id ASC""",
            (chunk_id,),
        ).fetchall()
        return [
            ProvenanceStep(
                id=r["id"],
                chunk_id=r["chunk_id"],
                source_id=r["source_id"],
                operation=r["operation"],
                parent_id=r["parent_id"],
                details=r["details"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
