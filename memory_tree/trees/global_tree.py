"""Global Tree — один узел на каждый UTC день.

Базируется на SQLite в таблице global_tree. Каждый day имеет
один узел (node_id = "global::YYYY-MM-DD") который собирает
chunk'и и может быть запаян (sealed) при достижении порога.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, NamedTuple

from memory_tree.config import DIGEST_BUFFER_SEAL_THRESHOLD


class GlobalAddResult(NamedTuple):
    """Result of adding a chunk to the Global Tree.

    Attributes:
        node_id: The global node ID ("global::YYYY-MM-DD").
        chunk_count: Total chunk count in the node after addition.
        is_sealed: Whether the node was sealed by this addition.
    """
    node_id: str
    chunk_count: int
    is_sealed: bool


def today_utc() -> str:
    """Return today's UTC date as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _node_id(date: str) -> str:
    """Build global node ID from date string."""
    return f"global::{date}"


class GlobalTree:
    """Global Tree — один узел на каждый UTC день.

    Собирает chunk'и со всего pipeline в per-day узлы.
    При достижении DIGEST_BUFFER_SEAL_THRESHOLD узел
    автоматически запаивается (sealed).

    Attributes:
        _conn: Database connection.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def add_chunk(self, chunk_id: str, content: str,
                  date: str | None = None) -> GlobalAddResult:
        """Add a chunk to the global tree for *date*.

        1. Get or create the global node for the given date.
        2. Append chunk_id to the chunk_ids JSON array.
        3. Increment token_count (approximate: len(content) // 4).
        4. If chunk_count >= DIGEST_BUFFER_SEAL_THRESHOLD, seal the node.

        Args:
            chunk_id: Chunk identifier.
            content: Chunk text content (for token estimation).
            date: UTC date string (YYYY-MM-DD). Defaults to today UTC.

        Returns:
            GlobalAddResult with node status after addition.
        """
        if date is None:
            date = today_utc()

        nid = _node_id(date)
        node = self.get_or_create_node(date)

        # Append chunk_id to chunk_ids
        chunk_ids: list[str] = json.loads(node["chunk_ids"] or "[]")
        if chunk_id not in chunk_ids:
            chunk_ids.append(chunk_id)

        token_estimate = max(1, len(content) // 4)
        new_token_count = (node["token_count"] or 0) + token_estimate

        self._conn.execute(
            """UPDATE global_tree
               SET chunk_ids = ?, token_count = ?
               WHERE node_id = ?""",
            (json.dumps(chunk_ids), new_token_count, nid),
        )
        self._conn.commit()

        chunk_count = len(chunk_ids)
        is_sealed = False

        # Auto-seal if threshold reached
        if chunk_count >= DIGEST_BUFFER_SEAL_THRESHOLD:
            self.seal_node(date, "auto-sealed")
            is_sealed = True

        return GlobalAddResult(
            node_id=nid,
            chunk_count=chunk_count,
            is_sealed=is_sealed,
        )

    def get_or_create_node(self, date: str) -> dict[str, Any]:
        """Get or create a global node for *date*.

        Creates an INSERT OR IGNORE so the first call creates
        the row; subsequent calls return the existing row.

        Args:
            date: UTC date string (YYYY-MM-DD).

        Returns:
            The global_tree row as a dict.
        """
        nid = _node_id(date)
        self._conn.execute(
            """INSERT OR IGNORE INTO global_tree
               (node_id, date, level, chunk_ids, token_count, created_at)
               VALUES (?, ?, 0, '[]', 0, datetime('now'))""",
            (nid, date),
        )
        self._conn.commit()

        row = self._conn.execute(
            "SELECT * FROM global_tree WHERE node_id = ?", (nid,)
        ).fetchone()
        return dict(row) if row else {}

    def seal_node(self, date: str, summary: str) -> bool:
        """Mark a global node as sealed with the given summary.

        Args:
            date: UTC date string.
            summary: Summary text for the node.

        Returns:
            True if the node was updated.
        """
        nid = _node_id(date)
        self._conn.execute(
            """UPDATE global_tree
               SET is_sealed = 1, summary = ?,
                   sealed_at = datetime('now')
               WHERE node_id = ? AND is_sealed = 0""",
            (summary, nid),
        )
        self._conn.commit()
        return self._conn.execute(
            "SELECT changes()"
        ).fetchone()[0] > 0

    def get_node(self, date: str) -> dict[str, Any] | None:
        """Get a global node by date.

        Args:
            date: UTC date string.

        Returns:
            The node dict, or None if not found.
        """
        nid = _node_id(date)
        row = self._conn.execute(
            "SELECT * FROM global_tree WHERE node_id = ?", (nid,)
        ).fetchone()
        return dict(row) if row else None

    def get_children(self, parent_id: str) -> list[dict[str, Any]]:
        """Get all child nodes of a given parent.

        Args:
            parent_id: The parent node ID.

        Returns:
            List of child node dicts.
        """
        rows = self._conn.execute(
            "SELECT * FROM global_tree WHERE parent_id = ? ORDER BY date ASC",
            (parent_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_weekly_summary(self, end_date: str) -> str | None:
        """Get a merged summary of 7 days ending on *end_date*.

        Fetches up to 7 nodes (including end_date) and merges
        their summary fields. If none have summaries, returns None.

        Args:
            end_date: The last day of the week (YYYY-MM-DD).

        Returns:
            Merged summary text, or None.
        """
        rows = self._conn.execute(
            """SELECT summary FROM global_tree
               WHERE date <= ? AND is_sealed = 1 AND summary IS NOT NULL
               ORDER BY date DESC LIMIT 7""",
            (end_date,),
        ).fetchall()

        summaries = [r["summary"] for r in rows if r["summary"]]
        if not summaries:
            return None
        return "\n---\n".join(summaries)
