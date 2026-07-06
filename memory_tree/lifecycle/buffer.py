"""L0 Buffer Manager — manages buffering of leaves before seal.

The Buffer collects admitted leaves for a single source/topic tree at L0.
When the buffer reaches capacity or goes stale, it triggers a seal via
the job queue.
"""

from __future__ import annotations

import sqlite3
import time
from typing import NamedTuple

from memory_tree.config import (
    BUFFER_SEAL_THRESHOLD,
    BUFFER_MAX_AGE_SECONDS,
)
from memory_tree.lifecycle.bucket import Bucket, _make_bucket_id
from memory_tree.lifecycle.leaf import Leaf
from memory_tree.utils.time_utils import now_utc


class BufferAddResult(NamedTuple):
    """Result of adding a leaf to a buffer.

    Attributes:
        sealed: Whether adding this leaf triggered a seal.
        bucket_id: The bucket ID (newly created if sealed, otherwise None).
    """

    sealed: bool
    bucket_id: str | None


class Buffer:
    """Manages L0 buffering for one source/topic tree.

    Collects admitted leaves and triggers seals when the buffer is full
    or stale. The buffer state is tracked via the leaves table (leaves in
    'buffering' state without a sealed bucket are in the active buffer).

    Attributes:
        tree_kind: Kind of tree ('source', 'topic', 'global').
        tree_key: Key within the tree kind.
        _conn: Database connection.
    """

    def __init__(self, tree_kind: str, tree_key: str, conn: sqlite3.Connection) -> None:
        self.tree_kind = tree_kind
        self.tree_key = tree_key
        self._conn = conn
        self._last_seal_time: float = time.time()

    @classmethod
    def load_state(
        cls,
        tree_kind: str,
        tree_key: str,
        conn: sqlite3.Connection,
    ) -> Buffer:
        """Load or create a buffer for the given tree.

        Args:
            tree_kind: Tree kind.
            tree_key: Tree key.
            conn: Database connection.

        Returns:
            Buffer instance with state loaded from DB.
        """
        return cls(tree_kind, tree_key, conn)

    def add_leaf(self, leaf: Leaf) -> BufferAddResult:
        """Add a leaf to this buffer.

        Transitions the leaf from 'admitted' to 'buffering'. If the
        buffer reaches capacity, triggers a seal and creates a new bucket.

        Args:
            leaf: The leaf to add (must be in 'admitted' state).

        Returns:
            BufferAddResult indicating if a seal was triggered.
        """
        # Find or create the current active L0 bucket
        bucket = self._get_or_create_active_bucket()

        # Transition leaf to buffering state
        leaf.buffer(self._conn, bucket.bucket_id, bucket_seq=bucket.leaf_count)

        # Increment bucket leaf count
        bucket.leaf_count += 1
        bucket.save(self._conn)

        # Check if buffer is full
        if bucket.leaf_count >= BUFFER_SEAL_THRESHOLD:
            return self._seal_bucket(bucket)

        return BufferAddResult(sealed=False, bucket_id=None)

    def _get_or_create_active_bucket(self) -> Bucket:
        """Get the current active L0 bucket, or create a new one.

        An active bucket is the latest unsealed L0 bucket for this tree.

        Returns:
            The active Bucket.
        """
        row = self._conn.execute(
            """SELECT bucket_id FROM buckets
               WHERE tree_kind = ? AND tree_key = ? AND level = 0
               AND is_sealed = 0
               ORDER BY seq DESC LIMIT 1""",
            (self.tree_kind, self.tree_key),
        ).fetchone()

        if row is not None:
            bucket = Bucket.load(row["bucket_id"], self._conn)
            if bucket is not None:
                return bucket

        # Find the latest seq
        last = self._conn.execute(
            """SELECT MAX(seq) as max_seq FROM buckets
               WHERE tree_kind = ? AND tree_key = ? AND level = 0""",
            (self.tree_kind, self.tree_key),
        ).fetchone()
        seq = (last["max_seq"] or -1) + 1

        return Bucket.create(self.tree_kind, self.tree_key, 0, seq, self._conn)

    def _seal_bucket(self, bucket: Bucket) -> BufferAddResult:
        """Seal a bucket and enqueue the seal job.

        Args:
            bucket: The bucket to seal.

        Returns:
            BufferAddResult for the sealed bucket.
        """
        # Mark the bucket — actual summarization happens in the worker pool
        bucket.is_sealed = True
        bucket.sealed_at = now_utc()
        bucket.save(self._conn)

        # Enqueue seal job for summarization
        self._enqueue_seal_job(bucket.bucket_id)

        self._last_seal_time = time.time()
        return BufferAddResult(sealed=True, bucket_id=bucket.bucket_id)

    def _enqueue_seal_job(self, bucket_id: str) -> None:
        """Enqueue a seal_l0 job for the worker pool.

        Args:
            bucket_id: Bucket to summarise.
        """
        import json

        dedupe_key = f"seal_l0::{bucket_id}"
        self._conn.execute(
            """INSERT OR IGNORE INTO mem_tree_jobs
               (kind, dedupe_key, payload, status, priority, max_retries, created_at)
               VALUES (?, ?, ?, 'pending', 1, ?, ?)""",
            (
                "seal_l0",
                dedupe_key,
                json.dumps({"bucket_id": bucket_id}),
                3,
                now_utc(),
            ),
        )
        self._conn.commit()

    def flush(self) -> Bucket | None:
        """Force-seal the current active buffer, even if below threshold.

        Returns:
            The sealed Bucket, or None if no active bucket to flush.
        """
        bucket = self._get_or_create_active_bucket()
        if bucket.leaf_count == 0:
            return None
        return self._seal_bucket(bucket)

    def size(self) -> int:
        """Return the current number of buffered leaves in this tree.

        Returns:
            Count of leaves in 'buffering' state for this tree.
        """
        row = self._conn.execute(
            """SELECT COUNT(*) as cnt FROM leaves l
               JOIN buckets b ON l.bucket_id = b.bucket_id
               WHERE b.tree_kind = ? AND b.tree_key = ?
               AND b.level = 0 AND b.is_sealed = 0
               AND l.state = 'buffering'""",
            (self.tree_kind, self.tree_key),
        ).fetchone()
        return row["cnt"]

    def is_stale(self) -> bool:
        """Check if the buffer has been idle past the max age.

        Returns:
            True if the buffer has not been sealed within MAX_AGE_SECONDS.
        """
        return (time.time() - self._last_seal_time) > BUFFER_MAX_AGE_SECONDS

    def save_state(self) -> None:
        """Persist any state changes (currently a no-op — writes happen per leaf/bucket)."""
        pass  # State is written immediately via leaf/bucket persistence
