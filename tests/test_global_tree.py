"""Tests for memory_tree.trees.global_tree — GlobalTree (Phase 4)."""

import json
import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.config import DIGEST_BUFFER_SEAL_THRESHOLD
from memory_tree.trees.global_tree import GlobalTree, GlobalAddResult, today_utc


@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()


# ===================================================================
# Helpers
# ===================================================================

def _insert_source(conn, source_id="source::test"):
    conn.execute(
        """INSERT OR IGNORE INTO sources
           (source_id, source_type, title, ingested_at)
           VALUES (?, 'test', 'Test Source', datetime('now'))""",
        (source_id,),
    )
    conn.commit()


def _insert_chunk(conn, chunk_id, source_id="source::test",
                  content="Some meaningful content here.", seq_index=0):
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', datetime('now'))""",
        (chunk_id, source_id, seq_index, content, content),
    )
    conn.commit()


# ===================================================================
# TestGlobalTree
# ===================================================================

class TestGlobalTree:
    """Tests for the GlobalTree class — per-day digest nodes."""

    def test_get_or_create_node_creates_new(self, db_conn):
        """get_or_create_node creates a new node for an unknown date."""
        tree = GlobalTree(db_conn)
        node = tree.get_or_create_node("2026-01-15")

        assert node["node_id"] == "global::2026-01-15"
        assert node["date"] == "2026-01-15"
        assert node["level"] == 0
        assert node["chunk_ids"] == "[]"
        assert node["token_count"] == 0
        assert node["is_sealed"] == 0
        assert node["created_at"] is not None

    def test_get_or_create_node_returns_existing(self, db_conn):
        """get_or_create_node returns the same row on second call."""
        tree = GlobalTree(db_conn)
        node1 = tree.get_or_create_node("2026-06-01")
        node2 = tree.get_or_create_node("2026-06-01")

        assert node1["node_id"] == node2["node_id"]
        assert node2["chunk_ids"] == "[]"

    def test_add_chunk_single(self, db_conn):
        """add_chunk adds a chunk and returns correct result."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Test content for the global tree.")

        tree = GlobalTree(db_conn)
        result = tree.add_chunk("chunk::001", "Test content for the global tree.", "2026-03-10")

        assert isinstance(result, GlobalAddResult)
        assert result.node_id == "global::2026-03-10"
        assert result.chunk_count == 1
        assert result.is_sealed is False

    def test_add_chunk_appends_to_existing(self, db_conn):
        """add_chunk appends chunk_id to existing node."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Content A.", seq_index=0)
        _insert_chunk(db_conn, "chunk::002", content="Content B.", seq_index=1)

        tree = GlobalTree(db_conn)
        tree.add_chunk("chunk::001", "Content A.", "2026-04-01")
        result = tree.add_chunk("chunk::002", "Content B.", "2026-04-01")

        assert result.chunk_count == 2
        assert result.is_sealed is False

        node = tree.get_node("2026-04-01")
        assert node is not None
        chunk_ids = json.loads(node["chunk_ids"])
        assert chunk_ids == ["chunk::001", "chunk::002"]

    def test_add_chunk_dedup(self, db_conn):
        """add_chunk does not add the same chunk_id twice."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Content.", seq_index=0)

        tree = GlobalTree(db_conn)
        tree.add_chunk("chunk::001", "Content.", "2026-05-01")
        result = tree.add_chunk("chunk::001", "Content.", "2026-05-01")

        assert result.chunk_count == 1  # Still 1 — no duplicate

    def test_add_chunk_token_count(self, db_conn):
        """add_chunk increments token_count by len(content)//4."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::tk1", content="A" * 40, seq_index=0)
        _insert_chunk(db_conn, "chunk::tk2", content="B" * 80, seq_index=1)

        tree = GlobalTree(db_conn)
        tree.add_chunk("chunk::tk1", "A" * 40, "2026-07-01")
        result = tree.add_chunk("chunk::tk2", "B" * 80, "2026-07-01")

        node = tree.get_node("2026-07-01")
        assert node is not None
        # 40//4 = 10, 80//4 = 20, total = 30
        assert node["token_count"] == 30

    def test_add_chunk_auto_seal(self, db_conn):
        """add_chunk seals the node when chunk_count reaches DIGEST_BUFFER_SEAL_THRESHOLD."""
        _insert_source(db_conn)
        tree = GlobalTree(db_conn)

        # Add chunks up to the threshold
        for i in range(DIGEST_BUFFER_SEAL_THRESHOLD - 1):
            cid = f"chunk::pre_{i:03d}"
            _insert_chunk(db_conn, cid, content=f"Content {i}", seq_index=i)
            result = tree.add_chunk(cid, f"Content {i}", "2026-08-15")
            assert result.is_sealed is False  # Not sealed yet

        # Add the threshold chunk — should trigger seal
        _insert_chunk(db_conn, "chunk::seal_trigger",
                      content="Trigger content", seq_index=DIGEST_BUFFER_SEAL_THRESHOLD)
        result = tree.add_chunk("chunk::seal_trigger",
                                "Trigger content", "2026-08-15")

        assert result.chunk_count == DIGEST_BUFFER_SEAL_THRESHOLD
        assert result.is_sealed is True

        node = tree.get_node("2026-08-15")
        assert node is not None
        assert node["is_sealed"] == 1
        assert node["sealed_at"] is not None

    def test_add_chunk_defaults_to_today(self, db_conn):
        """add_chunk with no date uses today UTC."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::today", content="Today's content.")

        tree = GlobalTree(db_conn)
        result = tree.add_chunk("chunk::today", "Today's content.")

        expected_date = today_utc()
        assert result.node_id == f"global::{expected_date}"

    def test_get_node_found(self, db_conn):
        """get_node returns the node dict for an existing date."""
        tree = GlobalTree(db_conn)
        tree.get_or_create_node("2026-09-01")

        node = tree.get_node("2026-09-01")
        assert node is not None
        assert node["date"] == "2026-09-01"

    def test_get_node_not_found(self, db_conn):
        """get_node returns None for a date with no node."""
        tree = GlobalTree(db_conn)
        node = tree.get_node("2099-12-31")
        assert node is None

    def test_seal_node_success(self, db_conn):
        """seal_node marks node as sealed with summary."""
        tree = GlobalTree(db_conn)
        tree.get_or_create_node("2026-10-01")

        result = tree.seal_node("2026-10-01", "Test summary for October 1st.")
        assert result is True

        node = tree.get_node("2026-10-01")
        assert node["is_sealed"] == 1
        assert node["summary"] == "Test summary for October 1st."
        assert node["sealed_at"] is not None

    def test_seal_node_already_sealed(self, db_conn):
        """seal_node returns False if node is already sealed."""
        tree = GlobalTree(db_conn)
        tree.get_or_create_node("2026-11-01")
        tree.seal_node("2026-11-01", "First seal.")
        result = tree.seal_node("2026-11-01", "Second seal.")
        assert result is False

    def test_seal_node_no_node(self, db_conn):
        """seal_node on non-existent date does nothing (but returns False)."""
        tree = GlobalTree(db_conn)
        result = tree.seal_node("2099-01-01", "Ghost summary.")
        assert result is False

    def test_get_children(self, db_conn):
        """get_children returns child nodes sorted by date ascending.

        Children are linked via parent_id. This test creates nodes with
        explicit parent relationships.
        """
        tree = GlobalTree(db_conn)

        # Create parent node for a week
        tree.get_or_create_node("2026-12-01")
        tree.get_or_create_node("2026-12-02")
        tree.get_or_create_node("2026-12-03")

        # Set parent_id = 'weekly::2026-12-07' on these nodes directly
        for d in ["2026-12-01", "2026-12-02", "2026-12-03"]:
            nid = f"global::{d}"
            db_conn.execute(
                "UPDATE global_tree SET parent_id = 'weekly::2026-12-07' WHERE node_id = ?",
                (nid,),
            )
        db_conn.commit()

        children = tree.get_children("weekly::2026-12-07")
        assert len(children) == 3
        assert children[0]["date"] == "2026-12-01"
        assert children[1]["date"] == "2026-12-02"
        assert children[2]["date"] == "2026-12-03"

    def test_get_children_empty(self, db_conn):
        """get_children returns empty list when no children exist."""
        tree = GlobalTree(db_conn)
        children = tree.get_children("nonexistent::parent")
        assert children == []

    def test_get_weekly_summary(self, db_conn):
        """get_weekly_summary merges up to 7 sealed nodes' summaries."""
        tree = GlobalTree(db_conn)

        # Create 7 sealed nodes with summaries
        for i in range(1, 8):
            d = f"2026-02-{i:02d}"
            tree.get_or_create_node(d)
            tree.seal_node(d, f"Summary for {d}")

        result = tree.get_weekly_summary("2026-02-07")
        assert result is not None
        assert "Summary for 2026-02-07" in result
        assert "Summary for 2026-02-01" in result

    def test_get_weekly_summary_none_sealed(self, db_conn):
        """get_weekly_summary returns None when no sealed nodes have summaries."""
        tree = GlobalTree(db_conn)
        for i in range(1, 4):
            d = f"2026-03-{i:02d}"
            tree.get_or_create_node(d)

        result = tree.get_weekly_summary("2026-03-03")
        assert result is None

    def test_get_weekly_summary_limited_to_7(self, db_conn):
        """get_weekly_summary only considers up to 7 days ending on end_date."""
        tree = GlobalTree(db_conn)

        # Create 10 sealed nodes
        for i in range(1, 11):
            d = f"2026-04-{i:02d}"
            tree.get_or_create_node(d)
            tree.seal_node(d, f"Summary {i}")

        result = tree.get_weekly_summary("2026-04-10")
        assert result is not None
        # Should contain 7 summaries from April 4-10, not April 1-3
        assert "Summary 4" in result
        assert "Summary 3" not in result  # Too old
        assert "Summary 10" in result

    def test_get_weekly_summary_none_partial(self, db_conn):
        """get_weekly_summary returns None if none of the last 7 days have summaries."""
        tree = GlobalTree(db_conn)
        tree.get_or_create_node("2026-05-01")

        # Seal but with NULL summary — get_weekly_summary filters IS NOT NULL
        db_conn.execute(
            "UPDATE global_tree SET is_sealed = 1, summary = NULL WHERE node_id = 'global::2026-05-01'"
        )
        db_conn.commit()

        result = tree.get_weekly_summary("2026-05-01")
        assert result is None

    def test_today_utc_format(self):
        """today_utc() returns a YYYY-MM-DD string."""
        date_str = today_utc()
        assert len(date_str) == 10
        parts = date_str.split("-")
        assert len(parts) == 3
        assert len(parts[0]) == 4
        assert len(parts[1]) == 2
        assert len(parts[2]) == 2

    def test_add_chunk_content_token_estimate_min_one(self, db_conn):
        """Token estimate is at least 1 even for very short content."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::tiny", content="ab", seq_index=0)

        tree = GlobalTree(db_conn)
        tree.add_chunk("chunk::tiny", "ab", "2026-12-25")

        node = tree.get_node("2026-12-25")
        assert node is not None
        # len("ab") // 4 = 0 → max(1, 0) = 1
        assert node["token_count"] == 1
