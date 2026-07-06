"""Tests for memory_tree.queue.topic_route — topic routing job handler."""

import json
import sqlite3
from unittest.mock import patch

import pytest

from memory_tree.db import init_db
from memory_tree.queue.topic_route import (
    handle_topic_route,
    handle_topic_rebuild,
    get_hot_entities_awaiting_topic,
)
from memory_tree.queue.job import Job
from memory_tree.trees.hotness import HotnessTracker
from memory_tree.trees.topic import TopicTree
from memory_tree.config import HOTNESS_THRESHOLD


@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _insert_source(conn, source_id="source::test"):
    conn.execute(
        """INSERT OR IGNORE INTO sources
           (source_id, source_type, title, ingested_at)
           VALUES (?, 'test', 'Test Source', datetime('now'))""",
        (source_id,),
    )
    conn.commit()


def _insert_chunk(conn, chunk_id, source_id="source::test", content=None, seq_index=0):
    if content is None:
        content = f"Content for {chunk_id}"
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', datetime('now'))""",
        (chunk_id, source_id, seq_index, content, content),
    )
    conn.commit()


def _create_entity(conn, entity_name, entity_type="topic", hotness=1.0, level=1, is_topic_built=0):
    """Insert an entity directly into the entities table with given values."""
    conn.execute(
        """INSERT OR IGNORE INTO entities
           (entity_name, entity_type, hotness_score, mention_count, level, is_topic_built)
           VALUES (?, ?, ?, 1, ?, ?)""",
        (entity_name, entity_type, hotness, level, is_topic_built),
    )
    conn.commit()


def _link_chunk_to_entity(conn, chunk_id, entity_name):
    """Insert a chunk_entities link for an existing chunk and entity."""
    conn.execute(
        """INSERT OR IGNORE INTO chunk_entities
           (chunk_id, entity_id, confidence, extracted_at)
           VALUES (?, (SELECT entity_id FROM entities WHERE entity_name = ?),
                   0.8, datetime('now'))""",
        (chunk_id, entity_name),
    )
    conn.commit()


def _make_job(payload_dict, job_id=1):
    return Job(
        job_id=job_id,
        kind="topic_route",
        payload=json.dumps(payload_dict),
    )


# ===================================================================
# TestHandleTopicRoute
# ===================================================================

class TestHandleTopicRoute:
    """Tests for handle_topic_route with real DB."""

    def test_no_entity_name(self, db_conn):
        """Returns False when payload has no entity_name."""
        job = _make_job({"trigger_chunk": "chunk::001"})
        result = handle_topic_route(job, db_conn)
        assert result is False

    def test_entity_not_found(self, db_conn):
        """Returns False when entity doesn't exist in DB."""
        job = _make_job({"entity_name": "NonexistentEntity"})
        result = handle_topic_route(job, db_conn)
        assert result is False

    def test_entity_not_hot(self, db_conn):
        """Returns False when entity exists but level < 2."""
        _create_entity(db_conn, "WarmEntity", level=1, hotness=0.8)
        job = _make_job({"entity_name": "WarmEntity"})
        result = handle_topic_route(job, db_conn)
        assert result is False

        # Also test level 0
        _create_entity(db_conn, "ColdEntity", level=0, hotness=0.2)
        job2 = _make_job({"entity_name": "ColdEntity"})
        result2 = handle_topic_route(job2, db_conn)
        assert result2 is False

    def test_hot_entity_no_chunks(self, db_conn):
        """Returns False when hot entity has no linked chunks."""
        # Entity is hot (level 2) but has no chunks linked via chunk_entities
        _create_entity(db_conn, "OrphanEntity", level=2, hotness=2.5)

        job = _make_job({"entity_name": "OrphanEntity"})
        result = handle_topic_route(job, db_conn)
        assert result is False

    def test_hot_entity_builds_tree(self, db_conn):
        """Successfully builds topic tree for hot entity with linked chunks."""
        # Setup: source, chunk, hot entity with chunk link
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::topic001")
        _create_entity(db_conn, "HotTopic", level=2, hotness=2.5)
        _link_chunk_to_entity(db_conn, "chunk::topic001", "HotTopic")

        job = _make_job({"entity_name": "HotTopic"})
        result = handle_topic_route(job, db_conn)
        assert result is True

        # Verify topic tree was created
        topic_row = db_conn.execute(
            "SELECT * FROM topic_trees WHERE tree_id = ?",
            ("topic::HotTopic",),
        ).fetchone()
        assert topic_row is not None
        assert topic_row["entity_name"] == "HotTopic"

        # Tree should have leaf_count >= 0
        assert topic_row["leaf_count"] >= 0

    def test_is_topic_built_flag_set(self, db_conn):
        """After handling, is_topic_built = 1 for the entity."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::flag001")
        _create_entity(db_conn, "FlagEntity", level=2, hotness=3.0, is_topic_built=0)
        _link_chunk_to_entity(db_conn, "chunk::flag001", "FlagEntity")

        # Verify flag is 0 before
        row_before = db_conn.execute(
            "SELECT is_topic_built FROM entities WHERE entity_name = ?",
            ("FlagEntity",),
        ).fetchone()
        assert row_before["is_topic_built"] == 0

        job = _make_job({"entity_name": "FlagEntity"})
        result = handle_topic_route(job, db_conn)
        assert result is True

        # Verify flag is 1 after
        row_after = db_conn.execute(
            "SELECT is_topic_built FROM entities WHERE entity_name = ?",
            ("FlagEntity",),
        ).fetchone()
        assert row_after["is_topic_built"] == 1

    def test_hot_entity_with_multiple_chunks(self, db_conn):
        """Handles entities that appear in multiple chunks."""
        _insert_source(db_conn)

        # Entity must exist before linking chunks to it
        _create_entity(db_conn, "MultiEntity", level=2, hotness=4.0)

        # Create multiple chunks for the same entity
        for i in range(3):
            cid = f"chunk::multi_{i:03d}"
            _insert_chunk(db_conn, cid, seq_index=i)
            _link_chunk_to_entity(db_conn, cid, "MultiEntity")

        job = _make_job({"entity_name": "MultiEntity"})
        result = handle_topic_route(job, db_conn)
        assert result is True

        # Topic tree should have been built
        tree = TopicTree("MultiEntity", db_conn)
        assert tree is not None
        assert tree.entity_name == "MultiEntity"

    def test_entity_awaits_topic(self, db_conn):
        """get_hot_entities_awaiting_topic returns correct list of hot entities without topic trees."""
        # Create entities at various levels
        _create_entity(db_conn, "HotNotBuilt", level=2, hotness=2.5, is_topic_built=0)  # Should be in list
        _create_entity(db_conn, "HotAndBuilt", level=2, hotness=3.0, is_topic_built=1)  # Should NOT be in list
        _create_entity(db_conn, "WarmNotBuilt", level=1, hotness=0.8, is_topic_built=0)  # Should NOT (level < 2)
        _create_entity(db_conn, "ColdNotBuilt", level=0, hotness=0.2, is_topic_built=0)  # Should NOT

        awaiting = get_hot_entities_awaiting_topic(db_conn)
        assert "HotNotBuilt" in awaiting
        assert "HotAndBuilt" not in awaiting
        assert "WarmNotBuilt" not in awaiting
        assert "ColdNotBuilt" not in awaiting

        # Only one entity should match
        assert len(awaiting) == 1

    def test_entity_awaits_topic_multiple(self, db_conn):
        """Multiple hot entities awaiting topic should all be returned, sorted by hotness."""
        _create_entity(db_conn, "ZHot", level=2, hotness=2.0, is_topic_built=0)
        _create_entity(db_conn, "AHotter", level=2, hotness=5.0, is_topic_built=0)
        _create_entity(db_conn, "MHot", level=2, hotness=3.0, is_topic_built=0)

        awaiting = get_hot_entities_awaiting_topic(db_conn)
        assert len(awaiting) == 3
        # Should be sorted by hotness_score DESC
        assert awaiting == ["AHotter", "MHot", "ZHot"]


# ===================================================================
# TestHandleTopicRebuild
# ===================================================================

class TestHandleTopicRebuild:
    """Tests for handle_topic_rebuild convenience function."""

    def test_rebuild_nonexistent_entity(self, db_conn):
        """Returns False for nonexistent entity."""
        result = handle_topic_rebuild(db_conn, "Nonexistent")
        assert result is False

    def test_rebuild_cold_entity(self, db_conn):
        """Returns False for entity with level < 2."""
        _create_entity(db_conn, "ColdRebuild", level=1, hotness=0.8)
        result = handle_topic_rebuild(db_conn, "ColdRebuild")
        assert result is False

    def test_rebuild_hot_entity(self, db_conn):
        """Returns True when rebuilding for hot entity with linked chunks."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::rebuild001")
        _create_entity(db_conn, "RebuildEntity", level=2, hotness=3.0)
        _link_chunk_to_entity(db_conn, "chunk::rebuild001", "RebuildEntity")

        result = handle_topic_rebuild(db_conn, "RebuildEntity")
        assert result is True
