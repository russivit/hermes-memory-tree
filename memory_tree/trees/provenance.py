"""Provenance chain — tracks full lineage of chunks through Memory Tree."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, NamedTuple

from memory_tree.utils.time_utils import now_utc


class ProvenanceEvent(NamedTuple):
    """A single provenance record for a chunk operation."""
    id: int
    chunk_id: str
    source_id: str
    operation: str
    parent_id: str | None
    details: dict
    created_at: str


class ProvenanceEdge(NamedTuple):
    """An edge in the provenance graph."""
    from_node: str
    to_node: str
    relationship: str
    weight: float


class ProvenanceTracker:
    """Tracks full lineage of chunks through Memory Tree operations.

    Records operations (create, admit, seal, cascade) as provenance events
    and relationships between nodes as provenance edges.

    Attributes:
        _conn: Database connection.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def record(
        self,
        chunk_id: str,
        source_id: str,
        operation: str,
        parent_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        """Record a provenance event for a chunk operation.

        Args:
            chunk_id: The chunk identifier.
            source_id: The source document identifier.
            operation: Operation type (e.g., 'ingest', 'admit', 'seal', 'cascade').
            parent_id: Optional parent chunk or bucket ID.
            details: Optional metadata dict for the event.

        Returns:
            The new provenance record ID.
        """
        cur = self._conn.execute(
            """INSERT INTO provenance
               (chunk_id, source_id, operation, parent_id, details, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                chunk_id,
                source_id,
                operation,
                parent_id,
                json.dumps(details or {}),
                now_utc(),
            ),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def add_edge(
        self,
        from_node: str,
        to_node: str,
        relationship: str,
        weight: float = 1.0,
    ) -> int:
        """Add a provenance edge between two nodes.

        Args:
            from_node: Source node ID.
            to_node: Target node ID.
            relationship: Relationship type ('contains', 'summarizes',
                'derives_from', 'references').
            weight: Edge weight (default 1.0).

        Returns:
            The new edge ID.
        """
        cur = self._conn.execute(
            """INSERT INTO provenance_edges
               (from_node, to_node, relationship, weight, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (from_node, to_node, relationship, weight, now_utc()),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def get_chain(self, chunk_id: str) -> list[ProvenanceEvent]:
        """Get all provenance events for a chunk, in chronological order.

        Args:
            chunk_id: The chunk identifier.

        Returns:
            List of ProvenanceEvent from oldest to newest.
        """
        rows = self._conn.execute(
            """SELECT * FROM provenance
               WHERE chunk_id = ?
               ORDER BY created_at ASC, id ASC""",
            (chunk_id,),
        ).fetchall()
        return [
            ProvenanceEvent(
                id=r["id"],
                chunk_id=r["chunk_id"],
                source_id=r["source_id"],
                operation=r["operation"],
                parent_id=r["parent_id"],
                details=json.loads(r["details"] or "{}"),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_lineage(self, node_id: str) -> list[ProvenanceEdge]:
        """Get all provenance edges for a node (both incoming and outgoing).

        Args:
            node_id: Node identifier (chunk_id or bucket_id).

        Returns:
            List of ProvenanceEdge connected to this node.
        """
        rows = self._conn.execute(
            """SELECT from_node, to_node, relationship, weight
               FROM provenance_edges
               WHERE from_node = ? OR to_node = ?
               ORDER BY created_at ASC""",
            (node_id, node_id),
        ).fetchall()
        return [
            ProvenanceEdge(
                from_node=r["from_node"],
                to_node=r["to_node"],
                relationship=r["relationship"],
                weight=r["weight"],
            )
            for r in rows
        ]
