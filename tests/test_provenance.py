"""Tests for memory_tree.trees.provenance — ProvenanceTracker (Phase 5)."""

import json
import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.trees.provenance import ProvenanceTracker


@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()


def _insert_source(conn, source_id="source::test"):
    conn.execute(
        """INSERT OR IGNORE INTO sources
           (source_id, source_type, title, ingested_at)
           VALUES (?, 'test', 'Test Source', datetime('now'))""",
        (source_id,),
    )
    conn.commit()


def _insert_chunk(conn, chunk_id, source_id="source::test",
                  content="Some meaningful content here.", seq_index=0,
                  created_at=None):
    if created_at:
        conn.execute(
            """INSERT INTO chunks
               (chunk_id, source_id, seq_index, content, canonicalized,
                token_count, score_fast, language, created_at)
               VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', ?)""",
            (chunk_id, source_id, seq_index, content, content, created_at),
        )
    else:
        conn.execute(
            """INSERT INTO chunks
               (chunk_id, source_id, seq_index, content, canonicalized,
                token_count, score_fast, language, created_at)
               VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', datetime('now'))""",
            (chunk_id, source_id, seq_index, content, content),
        )
    conn.commit()


class TestProvenanceTracker:
    """Tests for the ProvenanceTracker class — lineage tracking."""

    def test_record(self, db_conn):
        """Record a provenance event, check return is int > 0."""
        _insert_source(db_conn, "source::prov")
        _insert_chunk(db_conn, "chunk::prov", source_id="source::prov", seq_index=0)

        tracker = ProvenanceTracker(db_conn)
        event_id = tracker.record(
            chunk_id="chunk::prov",
            source_id="source::prov",
            operation="ingest",
        )

        assert isinstance(event_id, int)
        assert event_id > 0

    def test_record_read_back(self, db_conn):
        """Record then get_chain, verify fields."""
        _insert_source(db_conn, "source::prov")
        _insert_chunk(db_conn, "chunk::prov", source_id="source::prov", seq_index=0)

        tracker = ProvenanceTracker(db_conn)
        tracker.record(
            chunk_id="chunk::prov",
            source_id="source::prov",
            operation="admit",
        )

        chain = tracker.get_chain("chunk::prov")
        assert len(chain) == 1
        event = chain[0]
        assert event.chunk_id == "chunk::prov"
        assert event.source_id == "source::prov"
        assert event.operation == "admit"
        assert event.parent_id is None
        assert event.details == {}
        assert event.created_at is not None

    def test_record_with_details(self, db_conn):
        """Record with details dict, read back matches."""
        _insert_source(db_conn, "source::prov")
        _insert_chunk(db_conn, "chunk::prov", source_id="source::prov", seq_index=0)

        tracker = ProvenanceTracker(db_conn)
        details = {"reason": "high_score", "score": 0.95}
        tracker.record(
            chunk_id="chunk::prov",
            source_id="source::prov",
            operation="seal",
            details=details,
        )

        chain = tracker.get_chain("chunk::prov")
        assert len(chain) == 1
        assert chain[0].details == details

    def test_record_with_parent(self, db_conn):
        """Record with parent_id."""
        _insert_source(db_conn, "source::prov")
        _insert_chunk(db_conn, "chunk::child", source_id="source::prov", seq_index=0)
        _insert_chunk(db_conn, "chunk::parent", source_id="source::prov", seq_index=1)

        tracker = ProvenanceTracker(db_conn)
        tracker.record(
            chunk_id="chunk::child",
            source_id="source::prov",
            operation="cascade",
            parent_id="chunk::parent",
        )

        chain = tracker.get_chain("chunk::child")
        assert len(chain) == 1
        assert chain[0].parent_id == "chunk::parent"

    def test_add_edge(self, db_conn):
        """Add an edge, verify return is int > 0."""
        tracker = ProvenanceTracker(db_conn)
        edge_id = tracker.add_edge(
            from_node="chunk::a",
            to_node="chunk::b",
            relationship="references",
        )

        assert isinstance(edge_id, int)
        assert edge_id > 0

    def test_add_edge_read_back(self, db_conn):
        """Add edge then get_lineage, verify fields."""
        tracker = ProvenanceTracker(db_conn)
        tracker.add_edge(
            from_node="chunk::a",
            to_node="chunk::b",
            relationship="references",
            weight=0.8,
        )

        lineage = tracker.get_lineage("chunk::a")
        assert len(lineage) == 1
        edge = lineage[0]
        assert edge.from_node == "chunk::a"
        assert edge.to_node == "chunk::b"
        assert edge.relationship == "references"
        assert edge.weight == 0.8

    def test_add_edge_invalid_relationship(self, db_conn):
        """Try invalid relationship, expect sqlite3.IntegrityError."""
        tracker = ProvenanceTracker(db_conn)
        with pytest.raises(sqlite3.IntegrityError):
            tracker.add_edge(
                from_node="chunk::a",
                to_node="chunk::b",
                relationship="invalid_rel",
            )

    def test_get_chain_empty(self, db_conn):
        """Chunk with no provenance returns empty list."""
        tracker = ProvenanceTracker(db_conn)
        chain = tracker.get_chain("chunk::no_prov")
        assert chain == []

    def test_get_lineage_empty(self, db_conn):
        """Node with no edges returns empty list."""
        tracker = ProvenanceTracker(db_conn)
        lineage = tracker.get_lineage("node::no_edges")
        assert lineage == []

    def test_get_lineage_both_directions(self, db_conn):
        """Add edges to/from a node, verify both appear."""
        tracker = ProvenanceTracker(db_conn)
        # Edge from node::center to node::right
        tracker.add_edge(
            from_node="node::center", to_node="node::right",
            relationship="references",
        )
        # Edge from node::left to node::center
        tracker.add_edge(
            from_node="node::left", to_node="node::center",
            relationship="references",
        )

        lineage = tracker.get_lineage("node::center")
        assert len(lineage) == 2
        from_nodes = {e.from_node for e in lineage}
        to_nodes = {e.to_node for e in lineage}
        assert "node::center" in from_nodes  # center -> right
        assert "node::center" in to_nodes    # left -> center
