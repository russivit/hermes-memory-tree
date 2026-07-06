"""Leaf state machine — manages transition of a chunk through lifecycle states.

States:
    pending_extraction → admitted → buffering → sealed
                        ↓
                     dropped
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from memory_tree.config import SCORE_ADMISSION_THRESHOLD
from memory_tree.utils.time_utils import now_utc


class Leaf:
    """A leaf represents a chunk in the memory tree lifecycle.

    Each leaf transitions through states: pending_extraction → admitted →
    buffering → sealed (or dropped from pending_extraction).

    Attributes:
        leaf_id: Unique leaf identifier (leaf::<chunk_id>).
        chunk_id: Reference to the chunk in the chunks table.
        state: Current lifecycle state.
        bucket_id: Bucket this leaf belongs to (set when buffering).
        bucket_seq: Sequence number within the bucket.
        entity_ids: JSON list of entity references.
        hotness: Numeric hotness score.
        created_at: ISO timestamp of creation.
        updated_at: ISO timestamp of last update.
    """

    VALID_TRANSITIONS: dict[str, set[str]] = {
        "pending_extraction": {"admitted", "dropped"},
        "admitted": {"buffering"},
        "buffering": {"sealed"},
        "sealed": set(),
        "dropped": set(),
    }

    def __init__(
        self,
        leaf_id: str,
        chunk_id: str,
        state: str = "pending_extraction",
        bucket_id: str | None = None,
        bucket_seq: int | None = None,
        entity_ids: str = "[]",
        hotness: float = 0.0,
        created_at: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        self.leaf_id = leaf_id
        self.chunk_id = chunk_id
        self.state = state
        self.bucket_id = bucket_id
        self.bucket_seq = bucket_seq
        self.entity_ids = entity_ids
        self.hotness = hotness
        self.created_at = created_at or now_utc()
        self.updated_at = updated_at or now_utc()

    @classmethod
    def from_chunk(
        cls,
        conn: sqlite3.Connection,
        chunk_id: str,
        source_id: str,
    ) -> Leaf:
        """Factory: create a Leaf from an existing chunk in the database.

        Creates the leaf row in the leaves table with state
        'pending_extraction' if it does not already exist.

        Args:
            conn: Database connection.
            chunk_id: Chunk identifier.
            source_id: Source identifier (used for leaf_id derivation).

        Returns:
            The newly created or existing Leaf.
        """
        leaf_id = f"leaf::{chunk_id}"
        now = now_utc()

        conn.execute(
            """INSERT OR IGNORE INTO leaves
               (leaf_id, chunk_id, state, created_at, updated_at)
               VALUES (?, ?, 'pending_extraction', ?, ?)""",
            (leaf_id, chunk_id, now, now),
        )
        conn.commit()

        return cls.load(leaf_id, conn)

    @classmethod
    def load(cls, leaf_id: str, conn: sqlite3.Connection) -> Leaf | None:
        """Load a leaf from the database by ID.

        Args:
            leaf_id: Leaf identifier.
            conn: Database connection.

        Returns:
            Leaf instance or None if not found.
        """
        row = conn.execute(
            "SELECT * FROM leaves WHERE leaf_id = ?", (leaf_id,)
        ).fetchone()
        if row is None:
            return None
        return cls(
            leaf_id=row["leaf_id"],
            chunk_id=row["chunk_id"],
            state=row["state"],
            bucket_id=row["bucket_id"],
            bucket_seq=row["bucket_seq"],
            entity_ids=row["entity_ids"],
            hotness=row["hotness"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def admit(self, conn: sqlite3.Connection) -> bool:
        """Transition from pending_extraction to admitted.

        Admission requires score >= SCORE_ADMISSION_THRESHOLD (checked
        via the chunk's score_fast field). Updates the database row.

        Args:
            conn: Database connection.

        Returns:
            True if transition succeeded, False otherwise.
        """
        if self.state != "pending_extraction":
            return False

        # Check score threshold
        row = conn.execute(
            "SELECT score_fast FROM chunks WHERE chunk_id = ?",
            (self.chunk_id,),
        ).fetchone()
        if row is None or row["score_fast"] < SCORE_ADMISSION_THRESHOLD:
            return False

        return self._transition(conn, "admitted")

    def drop(self, conn: sqlite3.Connection) -> bool:
        """Transition from pending_extraction to dropped.

        Args:
            conn: Database connection.

        Returns:
            True if transition succeeded, False otherwise.
        """
        if self.state != "pending_extraction":
            return False
        return self._transition(conn, "dropped")

    def buffer(
        self,
        conn: sqlite3.Connection,
        bucket_id: str,
        bucket_seq: int | None = None,
    ) -> bool:
        """Transition from admitted to buffering.

        Records the bucket assignment.

        Args:
            conn: Database connection.
            bucket_id: Target bucket identifier.
            bucket_seq: Sequence number within the bucket.

        Returns:
            True if transition succeeded, False otherwise.
        """
        if self.state != "admitted":
            return False
        self.bucket_id = bucket_id
        self.bucket_seq = bucket_seq
        return self._transition(conn, "buffering")

    def seal(self, conn: sqlite3.Connection) -> bool:
        """Transition from buffering to sealed.

        Args:
            conn: Database connection.

        Returns:
            True if transition succeeded, False otherwise.
        """
        if self.state != "buffering":
            return False
        return self._transition(conn, "sealed")

    def _transition(self, conn: sqlite3.Connection, new_state: str) -> bool:
        """Execute a state transition, persisting to the database.

        Args:
            conn: Database connection.
            new_state: Target state.

        Returns:
            True if the transition was valid and persisted.
        """
        allowed = self.VALID_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            return False

        self.state = new_state
        self.updated_at = now_utc()
        self._persist(conn)
        return True

    def _persist(self, conn: sqlite3.Connection) -> None:
        """Write current state to the database."""
        conn.execute(
            """UPDATE leaves SET
               state = ?, bucket_id = ?, bucket_seq = ?,
               entity_ids = ?, hotness = ?, updated_at = ?
               WHERE leaf_id = ?""",
            (
                self.state,
                self.bucket_id,
                self.bucket_seq,
                self.entity_ids,
                self.hotness,
                self.updated_at,
                self.leaf_id,
            ),
        )
        conn.commit()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this leaf to a plain dictionary.

        Returns:
            Dict with all leaf fields.
        """
        return {
            "leaf_id": self.leaf_id,
            "chunk_id": self.chunk_id,
            "state": self.state,
            "bucket_id": self.bucket_id,
            "bucket_seq": self.bucket_seq,
            "entity_ids": self.entity_ids,
            "hotness": self.hotness,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def __repr__(self) -> str:
        return (
            f"Leaf(leaf_id={self.leaf_id!r}, state={self.state!r}, "
            f"bucket_id={self.bucket_id!r})"
        )
