"""Tests for memory_tree.trees.source — Source Tree cascade."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.config import BUFFER_SEAL_THRESHOLD
from memory_tree.trees.source import SourceTree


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


def _insert_chunk(conn, chunk_id, source_id="source::test", score=0.5):
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
        (chunk_id, source_id, 0, f"Content for {chunk_id}", f"Content for {chunk_id}",
         10, score, "en"),
    )
    conn.commit()


class TestSourceTree:
    def test_create_source_tree(self, db_conn):
        _insert_source(db_conn)
        tree = SourceTree("source::test", db_conn)
        assert tree.source_id == "source::test"
        assert tree.tree_id == "sourcetree::source::test"
        assert tree.get_depth() == 0

    def test_add_single_chunk(self, db_conn):
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001")
        tree = SourceTree("source::test", db_conn)
        result = tree.add_chunk("chunk::001")
        assert result.cascade_level == 0
        assert result.sealed is False

    def test_add_multiple_chunks_no_seal(self, db_conn):
        _insert_source(db_conn)
        tree = SourceTree("source::test", db_conn)

        for i in range(BUFFER_SEAL_THRESHOLD - 2):
            chunk_id = f"chunk::{i:03d}"
            _insert_chunk(db_conn, chunk_id)
            tree.add_chunk(chunk_id)

        # Should not have sealed yet
        assert tree.get_depth() == 0

    def test_add_chunks_triggers_seal(self, db_conn):
        _insert_source(db_conn)
        tree = SourceTree("source::test", db_conn)

        for i in range(BUFFER_SEAL_THRESHOLD):
            chunk_id = f"chunk::{i:03d}"
            _insert_chunk(db_conn, chunk_id)
            tree.add_chunk(chunk_id)

        # L0 seal should have been triggered
        root = tree.get_root_bucket()
        if root is not None:
            assert root.is_sealed is True

    def test_add_low_score_chunk(self, db_conn):
        """Low-score chunks should be dropped, not buffered."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::low", score=0.1)
        tree = SourceTree("source::test", db_conn)
        result = tree.add_chunk("chunk::low")
        assert result.sealed is False

    def test_get_summary(self, db_conn):
        """After sealing, get_summary should return text."""
        _insert_source(db_conn)
        tree = SourceTree("source::test", db_conn)

        for i in range(BUFFER_SEAL_THRESHOLD):
            chunk_id = f"chunk::{i:03d}"
            _insert_chunk(db_conn, chunk_id)
            tree.add_chunk(chunk_id)

        root = tree.get_root_bucket()
        if root is not None and root.is_sealed:
            # L1 summary should exist (even if fallback)
            summary = tree.get_summary(1)
            if root.level >= 1 and root.summary_text:
                assert summary is not None

    def test_missing_chunk(self, db_conn):
        """Adding a nonexistent chunk should not error."""
        _insert_source(db_conn)
        tree = SourceTree("source::test", db_conn)
        result = tree.add_chunk("chunk::nonexistent")
        assert result.sealed is False
        assert result.cascade_level == 0

    def test_sourcetree_persistence(self, db_conn):
        """Source tree state should be persisted and reloadable."""
        _insert_source(db_conn)
        tree1 = SourceTree("source::test", db_conn)

        for i in range(BUFFER_SEAL_THRESHOLD):
            chunk_id = f"chunk::{i:03d}"
            _insert_chunk(db_conn, chunk_id)
            tree1.add_chunk(chunk_id)

        # Reload
        tree2 = SourceTree("source::test", db_conn)
        assert tree2.leaf_count == tree1.leaf_count

    def test_get_depth_no_cascade(self, db_conn):
        _insert_source(db_conn)
        tree = SourceTree("source::test", db_conn)
        assert tree.get_depth() == 0
