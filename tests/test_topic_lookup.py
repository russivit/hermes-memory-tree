"""Tests for memory_tree.retrieval.topic_lookup — TopicLookup (Phase 5)."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.retrieval.topic_lookup import TopicLookup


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


class TestTopicLookup:
    """Tests for the TopicLookup class — topic tree queries."""

    def test_get_topic_nonexistent(self, db_conn):
        """Non-existent entity returns None."""
        lookup = TopicLookup(db_conn)
        topic = lookup.get_topic("NoSuchEntity")
        assert topic is None

    def test_get_topic_exists(self, db_conn):
        """Insert topic_trees row, get_topic returns TopicInfo."""
        _insert_source(db_conn)
        db_conn.execute(
            """INSERT INTO entities (entity_name, entity_type, hotness_score, level, mention_count)
               VALUES ('Python', 'topic', 3.5, 2, 10)"""
        )
        db_conn.execute(
            """INSERT INTO topic_trees (tree_id, entity_name, hotness, leaf_count, depth, created_at)
               VALUES ('topic::Python', 'Python', 3.5, 10, 1, datetime('now'))"""
        )
        db_conn.commit()

        lookup = TopicLookup(db_conn)
        topic = lookup.get_topic("Python")

        assert topic is not None
        assert topic.entity_name == "Python"
        assert topic.hotness == 3.5
        assert topic.leaf_count == 10
        assert topic.depth == 1

    def test_get_summary_none(self, db_conn):
        """Entity with no topic tree returns None for summary."""
        lookup = TopicLookup(db_conn)
        summary = lookup.get_summary("NoSuchEntity")
        assert summary is None

    def test_list_hot_topics(self, db_conn):
        """Insert topic_trees with different hotness, filter hot topics."""
        # Insert two entities — one hot (level=2), one warm (level=1)
        db_conn.execute(
            """INSERT INTO entities (entity_name, entity_type, hotness_score, level, mention_count)
               VALUES ('HotEntity', 'topic', 3.0, 2, 5)"""
        )
        db_conn.execute(
            """INSERT INTO entities (entity_name, entity_type, hotness_score, level, mention_count)
               VALUES ('WarmEntity', 'topic', 0.8, 1, 2)"""
        )
        db_conn.execute(
            """INSERT INTO topic_trees (tree_id, entity_name, hotness, leaf_count, depth, created_at)
               VALUES ('topic::HotEntity', 'HotEntity', 3.0, 5, 1, datetime('now'))"""
        )
        db_conn.commit()

        lookup = TopicLookup(db_conn)
        hot_topics = lookup.list_hot_topics()

        assert len(hot_topics) == 1
        assert hot_topics[0].entity_name == "HotEntity"

    def test_list_warm_topics(self, db_conn):
        """Insert entities at level=1, list them as warm topics."""
        db_conn.execute(
            """INSERT INTO entities (entity_name, entity_type, hotness_score, level, mention_count)
               VALUES ('WarmEntity', 'topic', 0.8, 1, 2)"""
        )
        db_conn.execute(
            """INSERT INTO entities (entity_name, entity_type, hotness_score, level, mention_count)
               VALUES ('AnotherWarm', 'person', 0.6, 1, 3)"""
        )
        db_conn.execute(
            """INSERT INTO entities (entity_name, entity_type, hotness_score, level, mention_count)
               VALUES ('ColdEntity', 'concept', 0.1, 0, 1)"""
        )
        db_conn.commit()

        lookup = TopicLookup(db_conn)
        warm_topics = lookup.list_warm_topics()

        assert len(warm_topics) == 2
        names = [t.entity_name for t in warm_topics]
        assert "WarmEntity" in names
        assert "AnotherWarm" in names
        assert "ColdEntity" not in names

    def test_list_hot_topics_empty(self, db_conn):
        """No hot entities returns empty list."""
        lookup = TopicLookup(db_conn)
        hot_topics = lookup.list_hot_topics()
        assert hot_topics == []
