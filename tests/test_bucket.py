"""Tests for memory_tree.lifecycle.bucket — Bucket model."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.lifecycle.bucket import Bucket, _make_bucket_id


@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()


class TestBucket:
    def test_create_bucket(self, db_conn):
        bucket = Bucket.create("source", "source::test", 0, 0, db_conn)
        assert bucket is not None
        assert bucket.tree_kind == "source"
        assert bucket.tree_key == "source::test"
        assert bucket.level == 0
        assert bucket.seq == 0
        assert bucket.is_sealed is False
        assert bucket.leaf_count == 0

    def test_bucket_id_format(self, db_conn):
        bucket = Bucket.create("source", "src1", 0, 0, db_conn)
        expected = "bucket::source::src1::L0::0"
        assert bucket.bucket_id == expected

    def test_load_bucket(self, db_conn):
        created = Bucket.create("source", "src1", 0, 0, db_conn)
        loaded = Bucket.load(created.bucket_id, db_conn)
        assert loaded is not None
        assert loaded.bucket_id == created.bucket_id
        assert loaded.level == 0
        assert loaded.is_sealed is False

    def test_load_missing(self, db_conn):
        loaded = Bucket.load("bucket::nonexistent", db_conn)
        assert loaded is None

    def test_seal_bucket(self, db_conn):
        bucket = Bucket.create("source", "src1", 0, 0, db_conn)
        bucket.seal("Summary of content.", db_conn)
        assert bucket.is_sealed is True
        assert bucket.summary_text == "Summary of content."
        assert bucket.sealed_at is not None

        # Reload to verify persistence
        loaded = Bucket.load(bucket.bucket_id, db_conn)
        assert loaded.is_sealed is True
        assert loaded.summary_text == "Summary of content."

    def test_create_with_parent(self, db_conn):
        parent = Bucket.create("source", "src1", 1, 0, db_conn)
        child = Bucket.create("source", "src1", 0, 0, db_conn, parent_bucket=parent.bucket_id)
        assert child.parent_bucket == parent.bucket_id

        loaded = Bucket.load(child.bucket_id, db_conn)
        assert loaded.parent_bucket == parent.bucket_id

    def test_multiple_buckets_same_level(self, db_conn):
        b1 = Bucket.create("source", "src1", 0, 0, db_conn)
        b2 = Bucket.create("source", "src1", 0, 1, db_conn)
        assert b1.bucket_id != b2.bucket_id
        assert b2.seq == 1

    def test_different_tree_keys(self, db_conn):
        b1 = Bucket.create("source", "srcA", 0, 0, db_conn)
        b2 = Bucket.create("source", "srcB", 0, 0, db_conn)
        assert b1.bucket_id != b2.bucket_id

    def test_save_updates_persistence(self, db_conn):
        bucket = Bucket.create("topic", "t1", 0, 0, db_conn)
        bucket.leaf_count = 42
        bucket.save(db_conn)

        loaded = Bucket.load(bucket.bucket_id, db_conn)
        assert loaded.leaf_count == 42

    def test_to_dict(self, db_conn):
        bucket = Bucket.create("source", "src1", 0, 0, db_conn)
        d = bucket.to_dict()
        assert d["bucket_id"] == bucket.bucket_id
        assert d["level"] == 0
        assert d["is_sealed"] is False
        assert "created_at" in d

    def test_make_bucket_id(self):
        bid = _make_bucket_id("source", "test-key", 0, 5)
        assert bid == "bucket::source::test-key::L0::5"
        bid2 = _make_bucket_id("topic", "t1", 2, 0)
        assert bid2 == "bucket::topic::t1::L2::0"
