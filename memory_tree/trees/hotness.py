"""Hotness tracking for entities with exponential decay, Fibonacci session decay,
and logarithmic cross-session aging.

Tracks entity mention frequency and applies exponential decay over time.
Uses type-weighted hotness: person=1.5, project=1.3, topic=1.0, concept=0.8, place=0.6

Within a session, repeated mentions of the same entity contribute diminishing
hotness via Fibonacci/golden-ratio decay (1/φ^n). Cross-session, older mentions
decay faster via logarithmic aging (Ebbinghaus forgetting curve).
"""

from __future__ import annotations

import logging
import math
import sqlite3
from datetime import datetime, timezone
from typing import NamedTuple

from memory_tree.config import (
    HOTNESS_HALF_LIFE_HOURS,
    HOTNESS_THRESHOLD,
    HOTNESS_WARM_THRESHOLD,
    HOTNESS_MAX_ENTITIES,
    HOTNESS_PRUNE_THRESHOLD,
    HOTNESS_RECENCY_HOURS,
    HOTNESS_AGING_WEEK_FACTOR,
    HOTNESS_AGING_MONTH_FACTOR,
)
from memory_tree.utils.time_utils import now_utc

logger = logging.getLogger(__name__)

# Golden ratio — used for Fibonacci session decay
PHI = (1 + 5 ** 0.5) / 2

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


class EntityWithDecayInfo(NamedTuple):
    """Entity information with decay/aging metadata from get_hot_entities_with_decay."""

    entity: EntityInfo
    session_multiplier: float
    aging_factor: float
    effective_hotness: float


class HotnessTracker:
    """Tracks entity hotness with exponential decay, Fibonacci session decay,
    and logarithmic cross-session aging (Ebbinghaus forgetting curve).

    Each mention adds confidence * type_weight to the hotness score, modulated by:
      - Session multiplier: 1/φ^(n-1) for the nth mention today (Fibonacci decay)
      - Aging factor: based on days since last mention (logarithmic aging)

    Hotness decays exponentially (half-life: HOTNESS_HALF_LIFE_HOURS hours).
    Cross-session logarithmic aging is applied on top during decay_all().

    Args:
        conn: Database connection.
    """

    # Fibonacci sequence used as decay-factor denominators
    HOTNESS_FIBONACCI_SEQUENCE = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def _get_session_multiplier(self, entity_name: str, session_date: str) -> float:
        """Return Fibonacci decay multiplier based on mention count today.

        Uses HOTNESS_FIBONACCI_SEQUENCE [1, 1, 2, 3, 5, 8, 13, …] as denominators:
          count=0 (1st mention): 1/1 = 1.0  (full weight)
          count=1 (2nd mention): 1/1 = 1.0  (full weight)
          count=2 (3rd mention): 1/2 = 0.5
          count=3 (4th mention): 1/3 ≈ 0.333
          count=4 (5th mention): 1/5 = 0.2
          count=5 (6th mention): 1/8 = 0.125
          …

        Beyond the precomputed sequence the golden-ratio approximation φ^n is used.

        Session resets daily — the counter is based on the date of extracted_at
        in the chunk_entities table.

        Args:
            entity_name: Name of the entity.
            session_date: The date string (YYYY-MM-DD HH:MM:SS or YYYY-MM-DD) of
                          the current mention.

        Returns:
            Float multiplier in (0, 1.0].
        """
        today = session_date[:10]  # "YYYY-MM-DD"
        count = self._conn.execute(
            """SELECT COUNT(*) FROM chunk_entities ce
               JOIN entities e ON ce.entity_id = e.entity_id
               WHERE e.entity_name = ? AND DATE(ce.extracted_at) = ?""",
            (entity_name, today),
        ).fetchone()[0]
        # count is the number of *previous* mentions today (before this one)
        fib = self.HOTNESS_FIBONACCI_SEQUENCE
        if count < len(fib):
            return 1.0 / fib[count]
        # Beyond precomputed sequence, approximate with golden ratio
        return 1.0 / (PHI ** count)

    def _get_aging_factor(self, entity_name: str) -> float:
        """Return logarithmic aging factor based on days since last mention.

        Ebbinghaus-style forgetting: older mentions decay faster.
          - ≤ 48h:    factor = 1.0 (no penalty)
          - 48h–7d:   factor = 1.0 / (1.0 + 0.3 * log(1 + days))
          - 7d+:      factor = 1.0 / (1.0 + 0.5 * log(1 + days))

        Args:
            entity_name: Name of the entity.

        Returns:
            Float factor in (0, 1.0].
        """
        row = self._conn.execute(
            "SELECT last_mentioned FROM entities WHERE entity_name = ?",
            (entity_name,),
        ).fetchone()

        if row is None or row["last_mentioned"] is None:
            return 1.0

        last_str = row["last_mentioned"]
        now_str = now_utc()
        try:
            last_dt = datetime.strptime(last_str, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
            now_dt = datetime.strptime(now_str, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            return 1.0

        days_since = max(0.0, (now_dt - last_dt).total_seconds() / 86400.0)

        if days_since <= HOTNESS_RECENCY_HOURS / 24.0:  # ≤ 48h
            return 1.0
        if days_since <= 7.0:  # 48h–7d
            return 1.0 / (1.0 + HOTNESS_AGING_WEEK_FACTOR * math.log(1.0 + days_since))
        # 7d+
        return 1.0 / (1.0 + HOTNESS_AGING_MONTH_FACTOR * math.log(1.0 + days_since))

    def record_mention(
        self,
        entity_name: str,
        entity_type: str,
        confidence: float,
        chunk_id: str,
    ) -> EntityResult:
        """Record a mention of an entity.

        1. Creates or updates the entity row.
        2. Applies Fibonacci session decay (within-session diminishing returns).
        3. Applies logarithmic aging (cross-session Ebbinghaus penalty).
        4. Inserts into chunk_entities.
        5. Updates level based on hotness.
        6. Evicts lowest hotness if MAX_HOT_ENTITIES exceeded.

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

        now = now_utc()

        # Step 1b: Apply Fibonacci session decay — look up today's mention count
        session_multiplier = self._get_session_multiplier(entity_name, now)
        # Step 1c: Apply logarithmic aging factor (cross-session)
        aging_factor = self._get_aging_factor(entity_name)
        adjusted_increment = hotness_increment * session_multiplier * aging_factor

        # Step 2: Update hotness and mention count with adjusted increment
        self._conn.execute(
            """UPDATE entities SET
               mention_count = mention_count + 1,
               last_mentioned = ?,
               hotness_score = hotness_score + ?
               WHERE entity_name = ?""",
            (now, adjusted_increment, entity_name),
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
        """Apply exponential decay and logarithmic aging to all entities.

        First applies the standard half-life exponential decay:
            hotness *= 0.5^(1 / HALF_LIFE_HOURS)

        Then applies per-entity logarithmic aging (Ebbinghaus forgetting curve):
            - ≤ 48h:    no penalty (factor = 1.0)
            - 48h–7d:   factor = 1.0 / (1.0 + 0.3 * log(1 + days))
            - 7d+:      factor = 1.0 / (1.0 + 0.5 * log(1 + days))

        Prunes entities below HOTNESS_PRUNE_THRESHOLD.

        Returns:
            Number of entities pruned.
        """
        # Step 1: Apply exponential decay to all entities
        decay_factor = 0.5 ** (1.0 / HOTNESS_HALF_LIFE_HOURS)
        self._conn.execute(
            "UPDATE entities SET hotness_score = hotness_score * ?",
            (decay_factor,),
        )

        # Step 2: Apply per-entity logarithmic aging factor
        rows = self._conn.execute(
            "SELECT entity_id, entity_name FROM entities"
        ).fetchall()
        for row in rows:
            aging_factor = self._get_aging_factor(row["entity_name"])
            if aging_factor < 1.0:
                self._conn.execute(
                    "UPDATE entities SET hotness_score = hotness_score * ? WHERE entity_id = ?",
                    (aging_factor, row["entity_id"]),
                )

        # Step 3: Recompute levels
        self._conn.execute(
            """UPDATE entities SET level = CASE
               WHEN hotness_score >= ? THEN 2
               WHEN hotness_score >= ? THEN 1
               ELSE 0 END""",
            (HOTNESS_THRESHOLD, HOTNESS_WARM_THRESHOLD),
        )

        # Step 4: Prune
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

    def get_hot_entities_with_decay(self, min_level: int = 2) -> list[EntityWithDecayInfo]:
        """Like get_hot_entities() but also returns decay/aging metadata.

        For each entity, computes the current session multiplier and aging factor,
        plus the effective hotness (hotness * aging_factor).

        Args:
            min_level: Minimum level (0=all, 1=warm, 2=hot).

        Returns:
            List of EntityWithDecayInfo, ordered by hotness descending.
        """
        rows = self._conn.execute(
            """SELECT entity_id, entity_name, entity_type, hotness_score,
                      mention_count, level, is_topic_built, last_mentioned, first_seen
               FROM entities
               WHERE level >= ?
               ORDER BY hotness_score DESC""",
            (min_level,),
        ).fetchall()

        results: list[EntityWithDecayInfo] = []
        for r in rows:
            entity_info = self._row_to_info(r)
            # Use the entity's own last_mentioned as the "session date"
            session_date = entity_info.last_mentioned or now_utc()
            session_mult = self._get_session_multiplier(
                entity_info.entity_name, session_date
            )
            aging_factor = self._get_aging_factor(entity_info.entity_name)
            effective = entity_info.hotness_score * aging_factor
            results.append(
                EntityWithDecayInfo(
                    entity=entity_info,
                    session_multiplier=session_mult,
                    aging_factor=aging_factor,
                    effective_hotness=effective,
                )
            )
        return results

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
