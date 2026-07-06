"""Bucket model — container for sealed chunk summaries at each tree level.

A bucket holds related content at a given level in the tree hierarchy
(L0 = raw chunks, L1 = chunk summaries, L2 = summary-of-summaries).
"""

from __future__ import annotations

import sqlite3
from typing import Any

from memory_tree.utils.time_utils import now_utc
from memory_tree.utils.id_gen import generate_chunk_id


def _make_bucket_id(
    tree_kind: str,
    tree_key: str,
    level: int,
    seq: int,
) -> str:
    """Generate a deterministic bucket ID.

    Format: bucket::<kind>::<key>::L<level>::<seq>
    """
    return f"bucket::{tree_kind}::{tree_key}::L{level}::{seq}"


class Bucket:
    """A bucket is a container for sealed chunks or summaries at one level.

    Buckets form the nodes of the memory tree. L0 buckets hold original
    chunks, L1 buckets hold summaries of L0 buckets, and so on up to
    the root.

    Attributes:
        bucket_id: Unique bucket identifier.
        tree_kind: Kind of tree ('source', 'topic', 'global').
        tree_key: Key within the tree kind (e.g. source_id).
        level: Level in the tree (0 = leaf, 1 = summary, 2 = summary-of-summaries).
        seq: Sequential number at this level.
        summary_text: Generated summary (None until sealed).
        summary_tokens: Token count of the summary.
        parent_bucket: Parent bucket ID (one level up).
        leaf_count: Number of leaves/chunks in this bucket.
        is_sealed: Whether this bucket has been sealed.
        sealed_at: Timestamp when sealed.
        created_at: Timestamp of creation.
    """

    def __init__(
        self,
        bucket_id: str,
        tree_kind: str,
        tree_key: str,
        level: int,
        seq: int,
        summary_text: str | None = None,
        summary_tokens: int | None = None,
        parent_bucket: str | None = None,
        leaf_count: int = 0,
        is_sealed: bool = False,
        sealed_at: str | None = None,
        created_at: str | None = None,
    ) -> None:
        self.bucket_id = bucket_id
        self.tree_kind = tree_kind
        self.tree_key = tree_key
        self.level = level
        self.seq = seq
        self.summary_text = summary_text
        self.summary_tokens = summary_tokens
        self.parent_bucket = parent_bucket
        self.leaf_count = leaf_count
        self.is_sealed = is_sealed
        self.sealed_at = sealed_at
        self.created_at = created_at or now_utc()

    @classmethod
    def create(
        cls,
        tree_kind: str,
        tree_key: str,
        level: int,
        seq: int,
        conn: sqlite3.Connection,
        parent_bucket: str | None = None,
    ) -> Bucket:
        """Create a new bucket and persist it to the database.

        Args:
            tree_kind: Tree kind ('source', 'topic', 'global').
            tree_key: Key within the tree kind.
            level: Tree level (0, 1, 2).
            seq: Sequence number at this level.
            conn: Database connection.
            parent_bucket: Optional parent bucket ID.

        Returns:
            The newly created Bucket instance.
        """
        bucket_id = _make_bucket_id(tree_kind, tree_key, level, seq)
        now = now_utc()

        conn.execute(
            """INSERT OR IGNORE INTO buckets
               (bucket_id, tree_kind, tree_key, level, seq,
                parent_bucket, leaf_count, is_sealed, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?)""",
            (bucket_id, tree_kind, tree_key, level, seq, parent_bucket, now),
        )
        conn.commit()

        return cls(
            bucket_id=bucket_id,
            tree_kind=tree_kind,
            tree_key=tree_key,
            level=level,
            seq=seq,
            parent_bucket=parent_bucket,
            leaf_count=0,
            is_sealed=False,
            created_at=now,
        )

    @classmethod
    def load(cls, bucket_id: str, conn: sqlite3.Connection) -> Bucket | None:
        """Load a bucket from the database by ID.

        Args:
            bucket_id: Bucket identifier.
            conn: Database connection.

        Returns:
            Bucket instance or None if not found.
        """
        row = conn.execute(
            "SELECT * FROM buckets WHERE bucket_id = ?", (bucket_id,)
        ).fetchone()
        if row is None:
            return None
        return cls(
            bucket_id=row["bucket_id"],
            tree_kind=row["tree_kind"],
            tree_key=row["tree_key"],
            level=row["level"],
            seq=row["seq"],
            summary_text=row["summary_text"],
            summary_tokens=row["summary_tokens"],
            parent_bucket=row["parent_bucket"],
            leaf_count=row["leaf_count"],
            is_sealed=bool(row["is_sealed"]),
            sealed_at=row["sealed_at"],
            created_at=row["created_at"],
        )

    def save(self, conn: sqlite3.Connection) -> None:
        """Persist the current bucket state to the database.

        Args:
            conn: Database connection.
        """
        conn.execute(
            """UPDATE buckets SET
               summary_text = ?, summary_tokens = ?,
               leaf_count = ?, is_sealed = ?,
               sealed_at = ?, parent_bucket = ?
               WHERE bucket_id = ?""",
            (
                self.summary_text,
                self.summary_tokens,
                self.leaf_count,
                1 if self.is_sealed else 0,
                self.sealed_at,
                self.parent_bucket,
                self.bucket_id,
            ),
        )
        conn.commit()

    def seal(
        self,
        summary_text: str,
        conn: sqlite3.Connection,
        summary_tokens: int | None = None,
    ) -> None:
        """Mark this bucket as sealed with a summary.

        Args:
            summary_text: The generated summary text.
            conn: Database connection.
            summary_tokens: Token count of the summary (auto-calculated if None).
        """
        self.summary_text = summary_text
        self.is_sealed = True
        self.sealed_at = now_utc()

        if summary_tokens is not None:
            self.summary_tokens = summary_tokens
        else:
            # Approximate token count
            self.summary_tokens = max(1, len(summary_text) // 4)

        self.save(conn)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this bucket to a plain dictionary.

        Returns:
            Dict with all bucket fields.
        """
        return {
            "bucket_id": self.bucket_id,
            "tree_kind": self.tree_kind,
            "tree_key": self.tree_key,
            "level": self.level,
            "seq": self.seq,
            "summary_text": self.summary_text,
            "summary_tokens": self.summary_tokens,
            "parent_bucket": self.parent_bucket,
            "leaf_count": self.leaf_count,
            "is_sealed": self.is_sealed,
            "sealed_at": self.sealed_at,
            "created_at": self.created_at,
        }

    def __repr__(self) -> str:
        return (
            f"Bucket(bucket_id={self.bucket_id!r}, level={self.level}, "
            f"is_sealed={self.is_sealed}, leaf_count={self.leaf_count})"
        )
