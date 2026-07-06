"""Source Tree — manages L0→L1→L2 cascade for a single source.

When L0 buckets are sealed, their summaries are collected into L1 buckets.
When enough L1 buckets accumulate, they cascade into L2 buckets.
"""

from __future__ import annotations

import json
import sqlite3
from typing import NamedTuple

from memory_tree.config import MAX_DEPTH, BUFFER_SEAL_THRESHOLD
from memory_tree.lifecycle.bucket import Bucket, _make_bucket_id
from memory_tree.lifecycle.leaf import Leaf
from memory_tree.lifecycle.buffer import Buffer
from memory_tree.utils.time_utils import now_utc


class CascadeResult(NamedTuple):
    """Result of adding a chunk to a source tree.

    Attributes:
        bucket_id: The bucket that was created/sealed (None if no change).
        cascade_level: Level reached by cascade (0=no cascade, 1=L1, 2=L2).
        sealed: Whether any sealing occurred.
    """

    bucket_id: str | None
    cascade_level: int
    sealed: bool


def _source_tree_id(source_id: str) -> str:
    """Generate the source tree ID from a source ID."""
    return f"sourcetree::{source_id}"


class SourceTree:
    """Source Tree manages the L0→L1→L2 cascade for one source.

    Chunks are added to the L0 buffer via :meth:`add_chunk`. When the
    buffer reaches capacity, the L0 bucket is sealed and its content
    flows up to L1. When L1 buckets fill, they cascade to L2.

    Attributes:
        source_id: The source document identifier.
        tree_id: The source tree identifier.
        root_bucket: The root (highest-level) bucket, or None.
        leaf_count: Total leaf count.
        depth: Current tree depth.
        _conn: Database connection.
        _buffer: L0 buffer for this source.
    """

    def __init__(self, source_id: str, conn: sqlite3.Connection) -> None:
        self.source_id = source_id
        self.tree_id = _source_tree_id(source_id)
        self._conn = conn

        # Load state from DB or create
        self._ensure_source_tree()

        self.root_bucket: Bucket | None = None
        self.leaf_count: int = 0
        self.depth: int = 0
        self._load_state()

        # L0 buffer
        self._buffer = Buffer("source", source_id, conn)

    def _ensure_source_tree(self) -> None:
        """Ensure the source_trees row exists in the database."""
        self._conn.execute(
            """INSERT OR IGNORE INTO source_trees
               (tree_id, source_id, leaf_count, depth, created_at)
               VALUES (?, ?, 0, 0, ?)""",
            (self.tree_id, self.source_id, now_utc()),
        )
        self._conn.commit()

    def _load_state(self) -> None:
        """Load current tree state from the database."""
        row = self._conn.execute(
            "SELECT * FROM source_trees WHERE tree_id = ?",
            (self.tree_id,),
        ).fetchone()
        if row is None:
            return
        self.leaf_count = row["leaf_count"]
        self.depth = row["depth"]

        root_id = row["root_bucket"]
        if root_id:
            self.root_bucket = Bucket.load(root_id, self._conn)

    def _save_state(self) -> None:
        """Persist current tree state to the database."""
        self._conn.execute(
            """UPDATE source_trees SET
               root_bucket = ?, leaf_count = ?,
               depth = ?, last_sealed_at = ?
               WHERE tree_id = ?""",
            (
                self.root_bucket.bucket_id if self.root_bucket else None,
                self.leaf_count,
                self.depth,
                now_utc() if self.root_bucket else None,
                self.tree_id,
            ),
        )
        self._conn.commit()

    def add_chunk(self, chunk_id: str) -> CascadeResult:
        """Add a chunk to the source tree.

        1. Create/load the leaf for this chunk.
        2. Admit it (if score >= threshold).
        3. Add to L0 buffer.
        4. If L0 seals → cascade to L1 (and potentially L2).

        Args:
            chunk_id: Chunk identifier from the chunks table.

        Returns:
            CascadeResult describing what happened.
        """
        # Load the chunk
        chunk_row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if chunk_row is None:
            return CascadeResult(bucket_id=None, cascade_level=0, sealed=False)

        # Create/load leaf
        leaf = Leaf.from_chunk(self._conn, chunk_id, self.source_id)
        if leaf is None:
            return CascadeResult(bucket_id=None, cascade_level=0, sealed=False)

        # Attempt admission
        if leaf.state == "pending_extraction":
            admitted = leaf.admit(self._conn)
            if not admitted:
                leaf.drop(self._conn)
                return CascadeResult(bucket_id=None, cascade_level=0, sealed=False)

        if leaf.state != "admitted":
            return CascadeResult(bucket_id=None, cascade_level=0, sealed=False)

        # Add to buffer
        self.leaf_count += 1
        result = self._buffer.add_leaf(leaf)

        if not result.sealed:
            self._save_state()
            return CascadeResult(bucket_id=None, cascade_level=0, sealed=False)

        # L0 sealed — cascade up
        return self._handle_cascade(result.bucket_id)

    def _handle_cascade(self, bucket_id: str | None) -> CascadeResult:
        """Handle cascade after a bucket was sealed.

        Collects sealed siblings into parent buckets at each level.

        Args:
            bucket_id: The sealed bucket ID (should not be None here).

        Returns:
            CascadeResult with cascade info.
        """
        if bucket_id is None:
            return CascadeResult(bucket_id=None, cascade_level=0, sealed=False)

        bucket = Bucket.load(bucket_id, self._conn)
        if bucket is None:
            return CascadeResult(bucket_id=None, cascade_level=0, sealed=False)

        level = bucket.level
        if level >= MAX_DEPTH:
            self._save_state()
            return CascadeResult(bucket_id=bucket_id, cascade_level=level, sealed=True)

        # Check if siblings at this level can seal the parent
        parent_level = level + 1
        cascade_needed = self._check_cascade(bucket, parent_level)

        if not cascade_needed:
            self._save_state()
            return CascadeResult(bucket_id=bucket_id, cascade_level=level, sealed=True)

        # Create parent bucket (L1 from L0, L2 from L1)
        last_seq = self._next_seq(bucket.tree_kind, bucket.tree_key, parent_level)
        parent = Bucket.create(
            bucket.tree_kind,
            bucket.tree_key,
            parent_level,
            last_seq,
            self._conn,
            parent_bucket=None,
        )

        # Collect summaries from children
        child_buckets = self._get_child_buckets(bucket.bucket_id, parent_level)
        summaries = [b.summary_text or "" for b in child_buckets if b.summary_text]
        parent.leaf_count = len(child_buckets)

        # Mark parent as sealed (LLM summary will be done by worker pool)
        parent.is_sealed = True
        parent.sealed_at = now_utc()
        parent.save(self._conn)

        # Enqueue seal job for parent
        self._enqueue_seal_job(parent.bucket_id, parent_level)

        # Update tree record
        self.root_bucket = parent
        if parent_level > self.depth:
            self.depth = parent_level
        self._save_state()

        # Recurse if parent needs further cascade
        if parent_level < MAX_DEPTH:
            return CascadeResult(
                bucket_id=parent.bucket_id,
                cascade_level=parent_level,
                sealed=True,
            )

        return CascadeResult(
            bucket_id=parent.bucket_id,
            cascade_level=parent_level,
            sealed=True,
        )

    def _check_cascade(self, bucket: Bucket, parent_level: int) -> bool:
        """Check if enough siblings exist to trigger a cascade to parent_level.

        A cascade triggers when the number of sealed buckets at this level
        reaches BUFFER_SEAL_THRESHOLD.

        Args:
            bucket: The just-sealed bucket.
            parent_level: The parent level to check.

        Returns:
            True if cascade should proceed.
        """
        # Count sealed siblings at this level
        siblings = self._get_sealed_siblings(bucket.tree_kind, bucket.tree_key, bucket.level)
        # We cascade when we have at least BUFFER_SEAL_THRESHOLD / 2 siblings
        # (using a smaller threshold for higher levels)
        threshold = max(2, BUFFER_SEAL_THRESHOLD // 2)
        return len(siblings) >= threshold

    def _get_sealed_siblings(
        self,
        tree_kind: str,
        tree_key: str,
        level: int,
    ) -> list[Bucket]:
        """Get all sealed buckets at a given level for this tree.

        Args:
            tree_kind: Tree kind.
            tree_key: Tree key.
            level: Level to query.

        Returns:
            List of sealed Bucket instances.
        """
        rows = self._conn.execute(
            """SELECT bucket_id FROM buckets
               WHERE tree_kind = ? AND tree_key = ? AND level = ?
               AND is_sealed = 1
               ORDER BY seq ASC""",
            (tree_kind, tree_key, level),
        ).fetchall()

        buckets: list[Bucket] = []
        for row in rows:
            b = Bucket.load(row["bucket_id"], self._conn)
            if b is not None:
                buckets.append(b)
        return buckets

    def _get_child_buckets(
        self,
        parent_bucket_id: str,
        parent_level: int,
    ) -> list[Bucket]:
        """Get child buckets that roll up into a parent at the given level.

        Children are sealed buckets at (parent_level - 1) that have no
        parent_bucket assigned yet.

        Args:
            parent_bucket_id: The prospective parent bucket ID.
            parent_level: The parent level.

        Returns:
            List of child Bucket instances.
        """
        child_level = parent_level - 1
        rows = self._conn.execute(
            """SELECT bucket_id FROM buckets
               WHERE tree_kind = 'source' AND level = ?
               AND is_sealed = 1 AND parent_bucket IS NULL
               ORDER BY seq ASC LIMIT ?""",
            (child_level, BUFFER_SEAL_THRESHOLD),
        ).fetchall()

        buckets: list[Bucket] = []
        for row in rows:
            b = Bucket.load(row["bucket_id"], self._conn)
            if b is not None:
                # Assign parent
                b.parent_bucket = parent_bucket_id
                b.save(self._conn)
                buckets.append(b)
        return buckets

    def _next_seq(
        self,
        tree_kind: str,
        tree_key: str,
        level: int,
    ) -> int:
        """Get the next sequence number at a given level.

        Args:
            tree_kind: Tree kind.
            tree_key: Tree key.
            level: Level.

        Returns:
            The next sequence number (0-based).
        """
        row = self._conn.execute(
            """SELECT MAX(seq) as max_seq FROM buckets
               WHERE tree_kind = ? AND tree_key = ? AND level = ?""",
            (tree_kind, tree_key, level),
        ).fetchone()
        return (row["max_seq"] or -1) + 1

    def _enqueue_seal_job(self, bucket_id: str, level: int) -> None:
        """Enqueue a seal job for the worker pool.

        Args:
            bucket_id: Bucket to summarise.
            level: Level of the bucket (0=L0, 1=L1).
        """
        kind = f"seal_l{level}"
        dedupe_key = f"{kind}::{bucket_id}"
        self._conn.execute(
            """INSERT OR IGNORE INTO mem_tree_jobs
               (kind, dedupe_key, payload, status, priority, max_retries, created_at)
               VALUES (?, ?, ?, 'pending', 1, ?, ?)""",
            (
                kind,
                dedupe_key,
                json.dumps({"bucket_id": bucket_id}),
                3,
                now_utc(),
            ),
        )
        self._conn.commit()

    def get_root_bucket(self) -> Bucket | None:
        """Get the root (highest-level) bucket of this tree.

        Returns:
            The root Bucket, or None if no cascade has occurred.
        """
        return self.root_bucket

    def get_depth(self) -> int:
        """Get the current depth of the tree.

        Returns:
            Depth (0 = only L0, 1 = L0+L1, 2 = L0+L1+L2).
        """
        return self.depth

    def get_summary(self, level: int) -> str | None:
        """Get the summary at a given level.

        Args:
            level: Level to query (0, 1, or 2).

        Returns:
            Summary text, or None if not available.
        """
        if level == 0:
            return None  # L0 has individual chunks, not a summary
        if level < 0 or level > MAX_DEPTH:
            return None

        # Find the most recent sealed bucket at this level
        row = self._conn.execute(
            """SELECT bucket_id FROM buckets
               WHERE tree_kind = 'source' AND tree_key = ? AND level = ?
               AND is_sealed = 1 ORDER BY seq DESC LIMIT 1""",
            (self.source_id, level),
        ).fetchone()
        if row is None:
            return None
        bucket = Bucket.load(row["bucket_id"], self._conn)
        return bucket.summary_text if bucket else None
