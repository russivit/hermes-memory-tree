"""Tests for memory_tree.trees.topic — TopicTree."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.config import HOTNESS_THRESHOLD
from memory_tree.trees.topic import TopicTree
from memory_tree.trees.hotness import HotnessTracker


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


def _insert_chunk(conn, chunk_id, source_id="source::test"):
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, 0, ?, ?, 10, 0.5, 'en', datetime('now'))""",
        (chunk_id, source_id, f"Content for {chunk_id}", f"Content for {chunk_id}"),
    )
    conn.commit()


def _make_hot_entity(conn, entity_name="TestEntity", entity_type="topic"):
    """Create an entity at hotness level >= 2 so TopicTree.build will accept it."""
    _insert_source(conn)
    chunk_id = f"chunk::{entity_name}"
    _insert_chunk(conn, chunk_id)
    tracker = HotnessTracker(conn)
    # topic weight = 1.0, confidence = HOTNESS_THRESHOLD (2.0), hotness = 2.0 → level 2
    tracker.record_mention(entity_name, entity_type, HOTNESS_THRESHOLD, chunk_id)
    # Verify
    entity = tracker.get_entity(entity_name)
    assert entity is not None
    assert entity.level >= 2


class TestTopicTree:
    def test_build_non_hot_entity(self, db_conn):
        """build() returns None for entity at level < 2."""
        # Insert a non-hot entity directly via SQL
        db_conn.execute(
            """INSERT INTO entities
               (entity_name, entity_type, hotness_score, level)
               VALUES ('ColdEntity', 'topic', 0.3, 0)"""
        )
        db_conn.commit()

        tree = TopicTree.build("ColdEntity", db_conn)
        assert tree is None

    def test_build_hot_entity(self, db_conn):
        """build() creates a topic tree for hot entity."""
        _make_hot_entity(db_conn, "HotEntity")
        tree = TopicTree.build("HotEntity", db_conn)

        assert tree is not None
        assert tree.entity_name == "HotEntity"
        assert tree.leaf_count >= 0
        assert tree.tree_id == "topic::HotEntity"

    def test_tree_id_format(self, db_conn):
        """tree_id = 'topic::<entity_name>'."""
        _make_hot_entity(db_conn, "TreeIdTest")
        tree = TopicTree.build("TreeIdTest", db_conn)
        assert tree is not None
        assert tree.tree_id == "topic::TreeIdTest"
        assert tree.get_tree_id() == "topic::TreeIdTest"

    def test_topic_trees_row_created(self, db_conn):
        """topic_trees table gets row after tree creation."""
        _make_hot_entity(db_conn, "RowCheck")
        tree = TopicTree.build("RowCheck", db_conn)
        assert tree is not None

        row = db_conn.execute(
            "SELECT * FROM topic_trees WHERE tree_id = ?",
            ("topic::RowCheck",),
        ).fetchone()
        assert row is not None
        assert row["entity_name"] == "RowCheck"
        # hotness is 0.0 at topic_trees creation time (set by _ensure_topic_tree default)
        assert row["hotness"] == pytest.approx(0.0)

    def test_add_chunk(self, db_conn):
        """add_chunk() returns True for existing chunk."""
        _make_hot_entity(db_conn, "AddChunkTest")
        tree = TopicTree.build("AddChunkTest", db_conn)
        assert tree is not None

        # Insert another chunk with a different source and seq_index
        _insert_source(db_conn, "source::extra")
        _insert_chunk(db_conn, "chunk::extra", "source::extra")

        result = tree.add_chunk("chunk::extra")
        assert result is True
        assert tree.get_leaf_count() >= 2  # original chunk + new one

    def test_add_chunk_nonexistent(self, db_conn):
        """add_chunk() returns False for missing chunk."""
        _make_hot_entity(db_conn, "MissingChunk")
        tree = TopicTree.build("MissingChunk", db_conn)
        assert tree is not None

        result = tree.add_chunk("chunk::nonexistent")
        assert result is False

    def test_get_summary(self, db_conn):
        """get_summary() returns None for unsealed trees."""
        _make_hot_entity(db_conn, "SummaryTest")
        tree = TopicTree.build("SummaryTest", db_conn)
        assert tree is not None

        # No buckets sealed yet → summary should be None
        summary = tree.get_summary(1)
        assert summary is None

    def test_get_leaf_count(self, db_conn):
        """get_leaf_count() returns leaf count."""
        _make_hot_entity(db_conn, "LeafCountTest")
        tree = TopicTree.build("LeafCountTest", db_conn)
        assert tree is not None

        count = tree.get_leaf_count()
        assert isinstance(count, int)
        assert count >= 1

    def test_get_depth(self, db_conn):
        """get_depth() returns depth (initially 0)."""
        _make_hot_entity(db_conn, "DepthTest")
        tree = TopicTree.build("DepthTest", db_conn)
        assert tree is not None

        # Just built, L0 buffer with 1 leaf → depth 0
        depth = tree.get_depth()
        assert depth == 0

    def test_is_topic_built_flag(self, db_conn):
        """After build, entity.is_topic_built becomes True."""
        _make_hot_entity(db_conn, "BuiltFlagTest")

        # Verify flag is False before build
        entity_before = db_conn.execute(
            "SELECT is_topic_built FROM entities WHERE entity_name = ?",
            ("BuiltFlagTest",),
        ).fetchone()
        assert entity_before["is_topic_built"] == 0

        TopicTree.build("BuiltFlagTest", db_conn)

        # Verify flag is True after build
        row = db_conn.execute(
            "SELECT is_topic_built FROM entities WHERE entity_name = ?",
            ("BuiltFlagTest",),
        ).fetchone()
        assert row["is_topic_built"] == 1
