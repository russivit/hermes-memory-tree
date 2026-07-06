"""Hotness tracking for entities with exponential decay.

Tracks entity mention frequency and applies exponential decay over time.
Uses type-weighted hotness: person=1.5, project=1.3, topic=1.0, concept=0.8, place=0.6
"""

from __future__ import annotations

import logging
import sqlite3
from typing import NamedTuple

from memory_tree.config import (
    HOTNESS_HALF_LIFE_HOURS,
    HOTNESS_THRESHOLD,
    HOTNESS_WARM_THRESHOLD,
    HOTNESS_MAX_ENTITIES,
    HOTNESS_PRUNE_THRESHOLD,
)
from memory_tree.utils.time_utils import now_utc

logger = logging.getLogger(__name__)

# Type weight mapping
TYPE_WEIGHTS = {
    "person": 1.5,
    "project": 1.3,
    "topic": 1.0,
    "concept": 0.8,
    "place": 0.6,
    "unknown": 1.0,
}


class EntityResult(NamedTuple):
    """Result of recording a mention."""

    entity_id: int
    entity_name: str
    hotness: float
    level: int
    is_hot: bool


class EntityInfo(NamedTuple):
    """Full entity information from database."""

    entity_id: int
    entity_name: str
    entity_type: str
    hotness_score: float
    mention_count: int
    level: int
    is_topic_built: bool
    last_mentioned: str | None
    first_seen: str | None


class HotnessTracker:
    """Tracks entity hotness with exponential decay.

    Each mention adds confidence * type_weight to the hotness score.
    Hotness decays exponentially (half-life: HOTNESS_HALF_LIFE_HOURS hours).

    Args:
        conn: Database connection.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def record_mention(
        self,
        entity_name: str,
        entity_type: str,
        confidence: float,
        chunk_id: str,
    ) -> EntityResult:
        """Record a mention of an entity.

        1. Creates or updates the entity row.
        2. Inserts into chunk_entities.
        3. Updates level based on hotness.
        4. Evicts lowest hotness if MAX_HOT_ENTITIES exceeded.

        Args:
            entity_name: Name of the entity.
            entity_type: Type ('person','project','topic','concept','place').
            confidence: Extraction confidence (0.0-1.0).
            chunk_id: Chunk where entity was mentioned.

        Returns:
            EntityResult with updated state.
        """
        # Clean entity name
        entity_name = entity_name.strip()
        if not entity_name:
            raise ValueError("entity_name cannot be empty")

        weight = TYPE_WEIGHTS.get(entity_type, 1.0)
        hotness_increment = confidence * weight

        # Step 1: Create entity if not exists
        self._conn.execute(
            """INSERT OR IGNORE INTO entities (entity_name, entity_type)
               VALUES (?, ?)""",
            (entity_name, entity_type),
        )

        # Step 2: Update hotness and mention count
        now = now_utc()
        self._conn.execute(
            """UPDATE entities SET
               mention_count = mention_count + 1,
               last_mentioned = ?,
               hotness_score = hotness_score + ?
               WHERE entity_name = ?""",
            (now, hotness_increment, entity_name),
        )

        # Step 3: Insert into chunk_entities
        self._conn.execute(
            """INSERT OR IGNORE INTO chunk_entities (chunk_id, entity_id, confidence, extracted_at)
               VALUES (?, (SELECT entity_id FROM entities WHERE entity_name = ?), ?, ?)""",
            (chunk_id, entity_name, confidence, now),
        )

        # Step 4: Update level
        row = self._conn.execute(
            "SELECT entity_id, hotness_score FROM entities WHERE entity_name = ?",
            (entity_name,),
        ).fetchone()
        if row is None:
            return EntityResult(
                entity_id=0,
                entity_name=entity_name,
                hotness=0.0,
                level=0,
                is_hot=False,
            )

        entity_id = row["entity_id"]
        hotness = row["hotness_score"]
        level = self._compute_level(hotness)

        self._conn.execute(
            "UPDATE entities SET level = ? WHERE entity_id = ?",
            (level, entity_id),
        )

        # Step 5: Enforce MAX_HOT_ENTITIES
        self._enforce_max()

        self._conn.commit()

        return EntityResult(
            entity_id=entity_id,
            entity_name=entity_name,
            hotness=hotness,
            level=level,
            is_hot=(hotness >= HOTNESS_THRESHOLD),
        )

    def decay_all(self) -> int:
        """Apply exponential decay to all entities.

        Uses half-life formula: hotness *= exp(-ln(2) / half_life_hours)
        For hourly decay factor: e^(-ln(2) / 24) ≈ 0.9715 per hour
        Prunes entities below HOTNESS_PRUNE_THRESHOLD.

        Returns:
            Number of entities pruned.
        """
        # Apply decay: hotness *= 0.5^(1/24) for each hour of decay
        # Since we call this periodically, we decay by a single step
        decay_factor = 0.5 ** (1.0 / HOTNESS_HALF_LIFE_HOURS)

        self._conn.execute(
            "UPDATE entities SET hotness_score = hotness_score * ?",
            (decay_factor,),
        )

        # Recompute levels
        self._conn.execute(
            """UPDATE entities SET level = CASE
               WHEN hotness_score >= ? THEN 2
               WHEN hotness_score >= ? THEN 1
               ELSE 0 END""",
            (HOTNESS_THRESHOLD, HOTNESS_WARM_THRESHOLD),
        )

        # Prune
        pruned = self._conn.execute(
            "DELETE FROM entities WHERE hotness_score < ?",
            (HOTNESS_PRUNE_THRESHOLD,),
        ).rowcount

        self._conn.commit()
        return pruned

    def get_hot_entities(self, min_level: int = 2) -> list[EntityInfo]:
        """Get entities at or above the given level.

        Args:
            min_level: Minimum level (0=all, 1=warm, 2=hot).

        Returns:
            List of EntityInfo, ordered by hotness descending.
        """
        rows = self._conn.execute(
            """SELECT entity_id, entity_name, entity_type, hotness_score,
                      mention_count, level, is_topic_built, last_mentioned, first_seen
               FROM entities
               WHERE level >= ?
               ORDER BY hotness_score DESC""",
            (min_level,),
        ).fetchall()

        return [self._row_to_info(r) for r in rows]

    def get_entity(self, name: str) -> EntityInfo | None:
        """Look up an entity by name.

        Args:
            name: Entity name.

        Returns:
            EntityInfo or None if not found.
        """
        row = self._conn.execute(
            """SELECT entity_id, entity_name, entity_type, hotness_score,
                      mention_count, level, is_topic_built, last_mentioned, first_seen
               FROM entities WHERE entity_name = ?""",
            (name,),
        ).fetchone()
        return self._row_to_info(row) if row else None

    def get_chunks_for_entity(
        self, entity_name: str, limit: int = 20
    ) -> list[dict]:
        """Get chunks associated with an entity.

        Args:
            entity_name: Entity name.
            limit: Max chunks to return.

        Returns:
            List of chunk dicts with chunk_id, content, score_fast, confidence.
        """
        rows = self._conn.execute(
            """SELECT c.chunk_id, c.content, c.score_fast, ce.confidence
               FROM chunks c
               JOIN chunk_entities ce ON c.chunk_id = ce.chunk_id
               JOIN entities e ON ce.entity_id = e.entity_id
               WHERE e.entity_name = ?
               ORDER BY ce.extracted_at DESC
               LIMIT ?""",
            (entity_name, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_entities(self) -> list[EntityInfo]:
        """Get all tracked entities sorted by hotness descending.

        Returns:
            List of EntityInfo.
        """
        rows = self._conn.execute(
            """SELECT entity_id, entity_name, entity_type, hotness_score,
                      mention_count, level, is_topic_built, last_mentioned, first_seen
               FROM entities
               ORDER BY hotness_score DESC""",
        ).fetchall()
        return [self._row_to_info(r) for r in rows]

    # --- Internal helpers ---

    def _compute_level(self, hotness: float) -> int:
        """Compute entity level from raw hotness score."""
        if hotness >= HOTNESS_THRESHOLD:
            return 2
        if hotness >= HOTNESS_WARM_THRESHOLD:
            return 1
        return 0

    def _enforce_max(self) -> None:
        """Evict lowest-hotness entities if count exceeds MAX_HOT_ENTITIES.

        Only evicts entities at level 0 (not warm/hot). Hot/warm entities
        are never evicted.
        """
        count = self._conn.execute(
            "SELECT COUNT(*) as cnt FROM entities WHERE level > 0"
        ).fetchone()["cnt"]

        if count <= HOTNESS_MAX_ENTITIES:
            return

        # Find entities below warm threshold that are candidates for eviction
        # Delete the lowest hotness ones until we're under the max
        excess = count - HOTNESS_MAX_ENTITIES
        self._conn.execute(
            """DELETE FROM entities WHERE entity_id IN (
               SELECT entity_id FROM entities
               WHERE level = 0
               ORDER BY hotness_score ASC
               LIMIT ?
            )""",
            (excess,),
        )

    @staticmethod
    def _row_to_info(row: sqlite3.Row) -> EntityInfo:
        """Convert a DB row to EntityInfo."""
        return EntityInfo(
            entity_id=row["entity_id"],
            entity_name=row["entity_name"],
            entity_type=row["entity_type"],
            hotness_score=row["hotness_score"],
            mention_count=row["mention_count"],
            level=row["level"],
            is_topic_built=bool(row["is_topic_built"]),
            last_mentioned=row["last_mentioned"],
            first_seen=row["first_seen"],
        )
