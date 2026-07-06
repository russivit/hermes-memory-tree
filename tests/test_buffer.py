"""Tests for memory_tree.lifecycle.buffer — L0 Buffer Manager."""

import sqlite3
import time

import pytest

from memory_tree.config import BUFFER_SEAL_THRESHOLD, BUFFER_MAX_AGE_SECONDS
from memory_tree.db import init_db
from memory_tree.lifecycle.buffer import Buffer, BufferAddResult
from memory_tree.lifecycle.leaf import Leaf


@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()


def _insert_chunk(conn, chunk_id, score=0.5, content="Test chunk content.", seq_index=0):
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
        (chunk_id, "source::test", seq_index, content, content, 10, score, "en"),
    )
    conn.commit()


def _create_admitted_leaf(conn, chunk_id, seq_index=0):
    _insert_chunk(conn, chunk_id, seq_index=seq_index)
    leaf = Leaf.from_chunk(conn, chunk_id, "source::test")
    leaf.admit(conn)
    return leaf


class TestBuffer:
    def test_buffer_initial_size_zero(self, db_conn):
        buffer = Buffer("source", "source::test", db_conn)
        assert buffer.size() == 0

    def test_add_leaf(self, db_conn):
        leaf = _create_admitted_leaf(db_conn, "chunk::001")
        buffer = Buffer("source", "source::test", db_conn)
        result = buffer.add_leaf(leaf)
        assert isinstance(result, BufferAddResult)
        assert buffer.size() == 1

    def test_buffer_not_stale_initially(self, db_conn):
        buffer = Buffer("source", "source::test", db_conn)
        assert buffer.is_stale() is False

    def test_flush_empty_buffer(self, db_conn):
        buffer = Buffer("source", "source::test", db_conn)
        result = buffer.flush()
        assert result is None

    def test_seal_at_threshold(self, db_conn):
        """Adding BUFFER_SEAL_THRESHOLD leaves triggers a seal."""
        buffer = Buffer("source", "source::test", db_conn)

        # Add leaves just below threshold
        for i in range(BUFFER_SEAL_THRESHOLD - 1):
            leaf = _create_admitted_leaf(db_conn, f"chunk::{i:03d}", seq_index=i)
            result = buffer.add_leaf(leaf)
            if i < BUFFER_SEAL_THRESHOLD - 2:
                assert result.sealed is False

        # The last leaf should trigger seal
        last_leaf = _create_admitted_leaf(
            db_conn, f"chunk::{BUFFER_SEAL_THRESHOLD:03d}",
            seq_index=BUFFER_SEAL_THRESHOLD,
        )
        result = buffer.add_leaf(last_leaf)
        assert result.sealed is True
        assert result.bucket_id is not None
        assert "bucket::" in result.bucket_id

    def test_multiple_buckets(self, db_conn):
        """After seal, new leaves go into a new bucket."""
        buffer = Buffer("source", "source::test", db_conn)

        # Fill and seal first bucket with BUFFER_SEAL_THRESHOLD distinct leaves
        for i in range(BUFFER_SEAL_THRESHOLD):
            leaf = _create_admitted_leaf(db_conn, f"chunk::pre_{i:03d}", seq_index=900 + i)
            result = buffer.add_leaf(leaf)

        # The first bucket should now be sealed
        assert result.sealed is True
        first_bucket_id = result.bucket_id

        # Add a leaf to new (different) bucket
        new_leaf = _create_admitted_leaf(db_conn, "chunk::post", seq_index=1000)
        result2 = buffer.add_leaf(new_leaf)
        # New bucket should not immediately seal (1 leaf vs threshold=10)
        assert result2.sealed is False
        # Should be a different bucket
        if result2.bucket_id:
            assert result2.bucket_id != first_bucket_id

    def test_flush_nonempty(self, db_conn):
        buffer = Buffer("source", "source::test", db_conn)
        leaf = _create_admitted_leaf(db_conn, "chunk::flush")
        buffer.add_leaf(leaf)
        result = buffer.flush()
        assert result is not None
        # After flush, new buffer starts
        assert buffer.size() == 0

    def test_load_state(self, db_conn):
        buffer1 = Buffer("source", "source::test", db_conn)
        leaf = _create_admitted_leaf(db_conn, "chunk::load")
        buffer1.add_leaf(leaf)

        buffer2 = Buffer.load_state("source", "source::test", db_conn)
        assert buffer2.size() == 1
