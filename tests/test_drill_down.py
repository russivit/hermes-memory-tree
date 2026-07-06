"""Tests for memory_tree.retrieval.drill_down — DrillDown (Phase 5)."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.retrieval.drill_down import DrillDown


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


def _insert_leaf(conn, chunk_id, state="pending_extraction"):
    leaf_id = f"leaf::{chunk_id}"
    conn.execute(
        """INSERT OR IGNORE INTO leaves
           (leaf_id, chunk_id, state, created_at, updated_at)
           VALUES (?, ?, ?, datetime('now'), datetime('now'))""",
        (leaf_id, chunk_id, state),
    )
    conn.commit()


class TestDrillDown:
    """Tests for the DrillDown class — source tree navigation."""

    def test_get_tree_nonexistent(self, db_conn):
        """Non-existent source returns None."""
        drill = DrillDown(db_conn)
        tree = drill.get_tree("source::nonexistent")
        assert tree is None

    def test_get_tree_empty(self, db_conn):
        """Source with no buckets returns basic TreeInfo."""
        _insert_source(db_conn)
        # Create the source_trees row directly
        db_conn.execute(
            """INSERT INTO source_trees (tree_id, source_id, leaf_count, depth, created_at)
               VALUES ('sourcetree::source::test', 'source::test', 0, 0, datetime('now'))"""
        )
        db_conn.commit()

        drill = DrillDown(db_conn)
        tree = drill.get_tree("source::test")

        assert tree is not None
        assert tree.source_id == "source::test"
        assert tree.leaf_count == 0
        assert tree.depth == 0

    def test_get_level_empty(self, db_conn):
        """Non-existent bucket returns None."""
        drill = DrillDown(db_conn)
        level = drill.get_level("bucket::nonexistent")

        assert level is None

    def test_get_level_exists(self, db_conn):
        """Insert a bucket row, get_level returns LevelInfo."""
        _insert_source(db_conn)
        db_conn.execute(
            """INSERT INTO buckets (bucket_id, tree_kind, tree_key, level, seq,
                                    is_sealed, leaf_count, summary_text, created_at)
               VALUES ('bucket::l0_0', 'source', 'source::test', 0, 0,
                       1, 5, 'Test summary', datetime('now'))"""
        )
        db_conn.commit()

        drill = DrillDown(db_conn)
        level = drill.get_level("bucket::l0_0")

        assert level is not None
        assert level.bucket_id == "bucket::l0_0"
        assert level.level == 0
        assert level.leaf_count == 5
        assert level.is_sealed is True

    def test_get_leaves_nonexistent(self, db_conn):
        """Non-existent bucket returns empty list."""
        drill = DrillDown(db_conn)
        leaves = drill.get_leaves("bucket::nonexistent")
        assert leaves == []

    def test_get_bucket_chain_nonexistent(self, db_conn):
        """Non-existent source returns empty chain."""
        drill = DrillDown(db_conn)
        chain = drill.get_bucket_chain("source::nonexistent")
        assert chain == []

    def test_get_provenance_empty(self, db_conn):
        """Chunk with no provenance returns empty list."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::no_prov")

        drill = DrillDown(db_conn)
        prov = drill.get_provenance("chunk::no_prov")
        assert prov == []

    def test_source_tree_provenance(self, db_conn):
        """Insert a source tree row, get_tree returns info."""
        _insert_source(db_conn)
        db_conn.execute(
            """INSERT INTO source_trees (tree_id, source_id, leaf_count, depth, created_at)
               VALUES ('sourcetree::source::test', 'source::test', 42, 1, datetime('now'))"""
        )
        db_conn.commit()

        drill = DrillDown(db_conn)
        tree = drill.get_tree("source::test")

        assert tree is not None
        assert tree.leaf_count == 42
        assert tree.depth == 1
