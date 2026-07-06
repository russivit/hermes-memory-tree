"""Durable Job model for the memory tree job queue.

Jobs represent work items that are persisted in the mem_tree_jobs table
and processed by the worker pool. Supported job kinds:

- seal_l0: Summarize an L0 bucket
- seal_l1: Summarize an L1 bucket
- append_buffer: Add a leaf to a buffer (handled inline in Phase 2)
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from memory_tree.utils.time_utils import now_utc


class Job:
    """A durable job representing work for the memory tree queue.

    Attributes:
        job_id: Auto-incremented primary key.
        kind: Job kind ('seal_l0', 'seal_l1', 'append_buffer', ...).
        payload: JSON-serialisable dict with job parameters.
        status: Current status (pending, claimed, done, failed, cancelled).
        dedupe_key: Optional unique key for deduplication.
        priority: Job priority (higher = more urgent).
        max_retries: Maximum retry attempts before giving up.
        retry_count: Current retry count.
        lease_until: ISO timestamp when the claim lease expires.
        last_error: Error message from last failed attempt.
        created_at: ISO timestamp of creation.
        claimed_at: ISO timestamp when the job was claimed.
        done_at: ISO timestamp when the job completed.
    """

    def __init__(
        self,
        job_id: int,
        kind: str,
        payload: str = "{}",
        status: str = "pending",
        dedupe_key: str | None = None,
        priority: int = 0,
        max_retries: int = 3,
        retry_count: int = 0,
        lease_until: str | None = None,
        last_error: str | None = None,
        created_at: str | None = None,
        claimed_at: str | None = None,
        done_at: str | None = None,
    ) -> None:
        self.job_id = job_id
        self.kind = kind
        self.payload = payload
        self.status = status
        self.dedupe_key = dedupe_key
        self.priority = priority
        self.max_retries = max_retries
        self.retry_count = retry_count
        self.lease_until = lease_until
        self.last_error = last_error
        self.created_at = created_at or now_utc()
        self.claimed_at = claimed_at
        self.done_at = done_at

    @property
    def payload_dict(self) -> dict[str, Any]:
        """Deserialise the payload JSON string.

        Returns:
            Dict payload.
        """
        return json.loads(self.payload) if self.payload else {}

    def save(self, conn: sqlite3.Connection) -> int:
        """Insert this job into the database and return its job_id.

        If dedupe_key is set, uses INSERT OR IGNORE to skip duplicates.

        Args:
            conn: Database connection.

        Returns:
            The job_id (either newly assigned or existing).
        """
        if self.dedupe_key:
            conn.execute(
                """INSERT OR IGNORE INTO mem_tree_jobs
                   (kind, dedupe_key, payload, status, priority,
                    max_retries, retry_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.kind,
                    self.dedupe_key,
                    self.payload,
                    self.status,
                    self.priority,
                    self.max_retries,
                    self.retry_count,
                    self.created_at,
                ),
            )
            # Fetch existing job_id if there was a duplicate
            if self.job_id <= 0:
                row = conn.execute(
                    "SELECT job_id FROM mem_tree_jobs WHERE dedupe_key = ?",
                    (self.dedupe_key,),
                ).fetchone()
                if row:
                    self.job_id = row["job_id"]
        else:
            cursor = conn.execute(
                """INSERT INTO mem_tree_jobs
                   (kind, payload, status, priority, max_retries, retry_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.kind,
                    self.payload,
                    self.status,
                    self.priority,
                    self.max_retries,
                    self.retry_count,
                    self.created_at,
                ),
            )
            self.job_id = cursor.lastrowid

        conn.commit()
        return self.job_id

    def claim(
        self,
        conn: sqlite3.Connection,
        lease_seconds: int = 60,
    ) -> bool:
        """Attempt to claim this job for processing.

        Sets status to 'claimed' and records a lease expiry.

        Args:
            conn: Database connection.
            lease_seconds: Claim lease duration in seconds.

        Returns:
            True if the claim succeeded.
        """
        if self.status != "pending":
            return False

        from datetime import datetime, timedelta, timezone

        lease_time = datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)
        lease_str = lease_time.strftime("%Y-%m-%d %H:%M:%S")

        conn.execute(
            """UPDATE mem_tree_jobs SET
               status = 'claimed', lease_until = ?, claimed_at = ?
               WHERE job_id = ? AND status = 'pending'""",
            (lease_str, now_utc(), self.job_id),
        )
        conn.commit()

        # Verify claim
        row = conn.execute(
            "SELECT status FROM mem_tree_jobs WHERE job_id = ?",
            (self.job_id,),
        ).fetchone()
        if row and row["status"] == "claimed":
            self.status = "claimed"
            self.lease_until = lease_str
            self.claimed_at = now_utc()
            return True
        return False

    def complete(self, conn: sqlite3.Connection) -> None:
        """Mark this job as completed successfully.

        Args:
            conn: Database connection.
        """
        self.status = "done"
        self.done_at = now_utc()
        conn.execute(
            """UPDATE mem_tree_jobs SET
               status = 'done', done_at = ?
               WHERE job_id = ?""",
            (self.done_at, self.job_id),
        )
        conn.commit()

    def fail(self, conn: sqlite3.Connection, error: str) -> None:
        """Mark this job as failed with an error message.

        If retry_count < max_retries, resets status to 'pending'.
        Otherwise, marks as 'failed'.

        Args:
            conn: Database connection.
            error: Error description.
        """
        self.retry_count += 1
        self.last_error = error

        if self.retry_count < self.max_retries:
            self.status = "pending"
            self.lease_until = None
            conn.execute(
                """UPDATE mem_tree_jobs SET
                   status = 'pending', retry_count = ?,
                   last_error = ?, lease_until = NULL
                   WHERE job_id = ?""",
                (self.retry_count, error, self.job_id),
            )
        else:
            self.status = "failed"
            conn.execute(
                """UPDATE mem_tree_jobs SET
                   status = 'failed', retry_count = ?,
                   last_error = ?
                   WHERE job_id = ?""",
                (self.retry_count, error, self.job_id),
            )
        conn.commit()

    @classmethod
    def dequeue(
        cls,
        conn: sqlite3.Connection,
        kinds: list[str] | None = None,
    ) -> Job | None:
        """Dequeue the highest-priority pending job, optionally filtering by kind.

        Claims the job atomically with a lease.

        Args:
            conn: Database connection.
            kinds: Optional list of job kinds to accept.

        Returns:
            A claimed Job, or None if no work is available.
        """
        now = now_utc()

        # Release expired leases
        conn.execute(
            """UPDATE mem_tree_jobs SET
               status = 'pending', lease_until = NULL
               WHERE status = 'claimed' AND lease_until IS NOT NULL
               AND lease_until < ?""",
            (now,),
        )
        conn.commit()

        # Find next available job
        if kinds:
            placeholders = ",".join("?" * len(kinds))
            row = conn.execute(
                f"""SELECT job_id FROM mem_tree_jobs
                    WHERE status = 'pending' AND kind IN ({placeholders})
                    ORDER BY priority DESC, created_at ASC
                    LIMIT 1""",
                kinds,
            ).fetchone()
        else:
            row = conn.execute(
                """SELECT job_id FROM mem_tree_jobs
                   WHERE status = 'pending'
                   ORDER BY priority DESC, created_at ASC
                   LIMIT 1""",
            ).fetchone()

        if row is None:
            return None

        job = cls.load(row["job_id"], conn)
        if job is None:
            return None

        # Claim it
        if job.claim(conn):
            return job
        return None

    @classmethod
    def load(cls, job_id: int, conn: sqlite3.Connection) -> Job | None:
        """Load a job from the database by ID.

        Args:
            job_id: Job primary key.
            conn: Database connection.

        Returns:
            Job instance or None if not found.
        """
        row = conn.execute(
            "SELECT * FROM mem_tree_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if row is None:
            return None
        return cls(
            job_id=row["job_id"],
            kind=row["kind"],
            payload=row["payload"],
            status=row["status"],
            dedupe_key=row["dedupe_key"],
            priority=row["priority"],
            max_retries=row["max_retries"],
            retry_count=row["retry_count"],
            lease_until=row["lease_until"],
            last_error=row["last_error"],
            created_at=row["created_at"],
            claimed_at=row["claimed_at"],
            done_at=row["done_at"],
        )

    @classmethod
    def enqueue(
        cls,
        kind: str,
        payload: dict[str, Any],
        conn: sqlite3.Connection,
        dedupe_key: str | None = None,
        priority: int = 0,
        max_retries: int = 3,
    ) -> int:
        """Enqueue a new job (class method convenience).

        Args:
            kind: Job kind.
            payload: Job parameters dict.
            conn: Database connection.
            dedupe_key: Optional deduplication key.
            priority: Job priority.
            max_retries: Max retry attempts.

        Returns:
            The job_id of the enqueued job.
        """
        job = cls(
            job_id=0,
            kind=kind,
            payload=json.dumps(payload),
            status="pending",
            dedupe_key=dedupe_key,
            priority=priority,
            max_retries=max_retries,
        )
        return job.save(conn)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this job to a plain dictionary.

        Returns:
            Dict with all job fields.
        """
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "payload": self.payload,
            "status": self.status,
            "dedupe_key": self.dedupe_key,
            "priority": self.priority,
            "max_retries": self.max_retries,
            "retry_count": self.retry_count,
            "lease_until": self.lease_until,
            "last_error": self.last_error,
            "created_at": self.created_at,
            "claimed_at": self.claimed_at,
            "done_at": self.done_at,
        }

    def __repr__(self) -> str:
        return (
            f"Job(job_id={self.job_id}, kind={self.kind!r}, "
            f"status={self.status!r})"
        )
