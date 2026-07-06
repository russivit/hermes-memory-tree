"""Tests for memory_tree.lifecycle.leaf — Leaf state machine."""

import os
import sqlite3
import tempfile

import pytest

from memory_tree.db import init_db
from memory_tree.lifecycle.leaf import Leaf


@pytest.fixture
def db_conn():
    """Create a temporary in-memory database for testing."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()


def _insert_chunk(conn, chunk_id="chunk::abc", score=0.5, content="Test content"):
    """Helper: insert a chunk row for testing."""
    conn.execute(
        """INSERT INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
        (chunk_id, "source::test", 0, content, content, 10, score, "en"),
    )
    conn.commit()


class TestLeaf:
    def test_create_from_chunk(self, db_conn):
        _insert_chunk(db_conn)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        assert leaf is not None
        assert leaf.state == "pending_extraction"
        assert leaf.chunk_id == "chunk::abc"
        assert leaf.leaf_id == "leaf::chunk::abc"

    def test_from_chunk_idempotent(self, db_conn):
        _insert_chunk(db_conn)
        leaf1 = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        leaf2 = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        assert leaf1.leaf_id == leaf2.leaf_id

    def test_admit_success(self, db_conn):
        _insert_chunk(db_conn, score=0.5)  # Above threshold (0.3)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        assert leaf.admit(db_conn) is True
        assert leaf.state == "admitted"

    def test_admit_low_score(self, db_conn):
        _insert_chunk(db_conn, score=0.1)  # Below threshold
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        assert leaf.admit(db_conn) is False
        assert leaf.state == "pending_extraction"

    def test_drop(self, db_conn):
        _insert_chunk(db_conn)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        assert leaf.drop(db_conn) is True
        assert leaf.state == "dropped"

    def test_drop_fails_after_admit(self, db_conn):
        _insert_chunk(db_conn, score=0.5)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        leaf.admit(db_conn)
        assert leaf.drop(db_conn) is False

    def test_buffer_transition(self, db_conn):
        _insert_chunk(db_conn, score=0.5)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        leaf.admit(db_conn)
        assert leaf.buffer(db_conn, "bucket::test::L0::0", bucket_seq=0) is True
        assert leaf.state == "buffering"
        assert leaf.bucket_id == "bucket::test::L0::0"

    def test_seal_transition(self, db_conn):
        _insert_chunk(db_conn, score=0.5)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        leaf.admit(db_conn)
        leaf.buffer(db_conn, "bucket::test::L0::0")
        assert leaf.seal(db_conn) is True
        assert leaf.state == "sealed"

    def test_invalid_transition(self, db_conn):
        _insert_chunk(db_conn)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        # Cannot go directly to buffering
        assert leaf.buffer(db_conn, "bucket::x") is False
        # Cannot seal from pending
        assert leaf.seal(db_conn) is False

    def test_to_dict(self, db_conn):
        _insert_chunk(db_conn, score=0.5)
        leaf = Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        d = leaf.to_dict()
        assert d["leaf_id"] == "leaf::chunk::abc"
        assert d["state"] == "pending_extraction"
        assert "created_at" in d

    def test_load(self, db_conn):
        _insert_chunk(db_conn, score=0.5)
        Leaf.from_chunk(db_conn, "chunk::abc", "source::test")
        loaded = Leaf.load("leaf::chunk::abc", db_conn)
        assert loaded is not None
        assert loaded.chunk_id == "chunk::abc"

    def test_load_missing(self, db_conn):
        loaded = Leaf.load("leaf::nonexistent", db_conn)
        assert loaded is None
