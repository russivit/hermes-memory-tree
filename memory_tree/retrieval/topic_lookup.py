"""Topic tree lookup — search and navigate per-entity topic trees."""

from __future__ import annotations

import sqlite3
from typing import NamedTuple


class TopicInfo(NamedTuple):
    """Information about a topic tree."""
    entity_name: str
    hotness: float
    leaf_count: int
    depth: int
    summary: str | None


class TopicLookup:
    """Search and navigate per-entity topic trees.

    Provides methods to find topic trees by entity name, list hot topics,
    and retrieve summaries.

    Attributes:
        _conn: Database connection.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def get_topic(self, entity_name: str) -> TopicInfo | None:
        """Get topic tree info for an entity.

        Args:
            entity_name: Entity name.

        Returns:
            TopicInfo with tree stats, or None if no topic tree exists.
        """
        row = self._conn.execute(
            """SELECT tt.*, e.hotness_score
               FROM topic_trees tt
               JOIN entities e ON e.entity_name = tt.entity_name
               WHERE tt.entity_name = ?""",
            (entity_name,),
        ).fetchone()
        if row is None:
            return None

        summary: str | None = None
        if row["root_bucket"]:
            bucket = self._conn.execute(
                "SELECT summary_text FROM buckets WHERE bucket_id = ?",
                (row["root_bucket"],),
            ).fetchone()
            if bucket:
                summary = bucket["summary_text"]

        return TopicInfo(
            entity_name=row["entity_name"],
            hotness=float(row["hotness_score"]),
            leaf_count=row["leaf_count"],
            depth=row["depth"],
            summary=summary,
        )

    def get_summary(self, entity_name: str) -> str | None:
        """Get the summary for a topic tree's entity.

        Retrieves the summary from the root bucket of the topic tree.

        Args:
            entity_name: Entity name.

        Returns:
            Summary text, or None if not available.
        """
        info = self.get_topic(entity_name)
        return info.summary if info else None

    def list_hot_topics(self, min_hotness: float = 2.0) -> list[TopicInfo]:
        """List topic trees with hotness >= threshold.

        Args:
            min_hotness: Minimum hotness score (default 2.0).

        Returns:
            List of TopicInfo sorted by hotness descending.
        """
        rows = self._conn.execute(
            """SELECT tt.*, e.hotness_score
               FROM topic_trees tt
               JOIN entities e ON e.entity_name = tt.entity_name
               WHERE e.hotness_score >= ?
               ORDER BY e.hotness_score DESC""",
            (min_hotness,),
        ).fetchall()

        return [self._row_to_topic_info(r) for r in rows]

    def list_warm_topics(self) -> list[TopicInfo]:
        """List entities at level=1 (warm, not yet topic trees).

        Returns:
            List of TopicInfo for warm entities.
        """
        rows = self._conn.execute(
            """SELECT e.entity_name, e.hotness_score, 0 AS leaf_count,
                      0 AS depth, NULL AS root_bucket
               FROM entities e
               WHERE e.level = 1
               ORDER BY e.hotness_score DESC""",
        ).fetchall()

        result = []
        for r in rows:
            result.append(TopicInfo(
                entity_name=r["entity_name"],
                hotness=float(r["hotness_score"]),
                leaf_count=0,
                depth=0,
                summary=None,
            ))
        return result

    def _row_to_topic_info(self, row: sqlite3.Row) -> TopicInfo:
        """Convert a DB row to TopicInfo.

        Args:
            row: Database row with topic_trees + entities data.

        Returns:
            TopicInfo instance.
        """
        summary: str | None = None
        if row["root_bucket"]:
            bucket = self._conn.execute(
                "SELECT summary_text FROM buckets WHERE bucket_id = ?",
                (row["root_bucket"],),
            ).fetchone()
            if bucket:
                summary = bucket["summary_text"]

        return TopicInfo(
            entity_name=row["entity_name"],
            hotness=float(row["hotness_score"]),
            leaf_count=row["leaf_count"],
            depth=row["depth"],
            summary=summary,
        )
