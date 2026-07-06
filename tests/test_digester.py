"""Tests for memory_tree.pipeline.digester — Digester (Phase 4)."""

import json
import sqlite3
from unittest.mock import patch, MagicMock

import pytest

from memory_tree.db import init_db
from memory_tree.pipeline.digester import Digester, DigestResult
from memory_tree.lifecycle.sealer import Sealer, SealResult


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


def _setup_global_node(conn, date, chunk_ids, is_sealed=0):
    """Insert a global_tree node with given chunk_ids."""
    nid = f"global::{date}"
    conn.execute(
        """INSERT OR REPLACE INTO global_tree
           (node_id, date, level, chunk_ids, token_count, is_sealed, created_at)
           VALUES (?, ?, 0, ?, 100, ?, datetime('now'))""",
        (nid, date, json.dumps(chunk_ids), is_sealed),
    )
    conn.commit()


def _setup_daily_digest(conn, date, summary="Daily summary content",
                        node_count=1, entity_count=0):
    """Insert a daily_digests row."""
    conn.execute(
        """INSERT OR REPLACE INTO daily_digests
           (date, summary, node_count, entity_count, top_entities,
            emotional_tone, generated_at)
           VALUES (?, ?, ?, ?, '[]', 'neutral', datetime('now'))""",
        (date, summary, node_count, entity_count),
    )
    conn.commit()


# ===================================================================
# TestDigester
# ===================================================================

class TestDigester:
    """Tests for the Digester class — daily and weekly digest generation."""

    def test_generate_digest_no_global_node(self, db_conn):
        """generate_digest returns None when no global node exists."""
        digester = Digester(db_conn)
        result = digester.generate_digest("2026-01-01")
        assert result is None

    def test_generate_digest_no_chunks(self, db_conn):
        """generate_digest returns None when the global node has no chunks."""
        _setup_global_node(db_conn, "2026-01-15", [])
        digester = Digester(db_conn)
        result = digester.generate_digest("2026-01-15")
        assert result is None

    def test_generate_digest_empty_chunk_ids(self, db_conn):
        """generate_digest returns None when chunk_ids is JSON '[]'."""
        _setup_global_node(db_conn, "2026-02-01", [])
        digester = Digester(db_conn)
        result = digester.generate_digest("2026-02-01")
        assert result is None

    def test_generate_digest_no_chunk_content(self, db_conn):
        """generate_digest returns None when chunks exist but have no content."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::empty", content="", seq_index=0)
        _setup_global_node(db_conn, "2026-03-01", ["chunk::empty"])

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = digester.generate_digest("2026-03-01")
        # No texts collected → returns None
        assert result is None

    def test_generate_digest_fallback_summary(self, db_conn):
        """generate_digest works with fallback summarization (no sealer, no LLM)."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::digest_1",
                      content="Discussed project roadmap and sprint planning.",
                      seq_index=0)
        _setup_global_node(db_conn, "2026-04-10", ["chunk::digest_1"])

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = digester.generate_digest("2026-04-10")

        assert result is not None
        assert isinstance(result, DigestResult)
        assert result.date == "2026-04-10"
        assert isinstance(result.summary, str)
        assert len(result.summary) > 0
        assert result.emotional_tone in ("positive", "negative", "neutral")

    def test_generate_digest_with_sealer(self, db_conn):
        """generate_digest uses Sealer when provided."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::sealer_test",
                      content="Important progress on the core module.",
                      seq_index=0)
        _setup_global_node(db_conn, "2026-05-05", ["chunk::sealer_test"])

        mock_sealer = MagicMock(spec=Sealer)
        mock_sealer.summarize.return_value = SealResult(
            summary="Sealer generated summary.", token_count=25, method="llm",
        )

        digester = Digester(db_conn, sealer=mock_sealer)
        result = digester.generate_digest("2026-05-05")

        assert result is not None
        assert result.summary == "Sealer generated summary."
        assert mock_sealer.summarize.called

    def test_generate_digest_sealer_fallback_to_llm(self, db_conn):
        """When sealer fails, falls back to direct LLM call."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::sealer_fail",
                      content="Project alpha is making good progress.",
                      seq_index=0)
        _setup_global_node(db_conn, "2026-06-15", ["chunk::sealer_fail"])

        mock_sealer = MagicMock(spec=Sealer)
        mock_sealer.summarize.side_effect = Exception("Sealer unavailable")

        digester = Digester(db_conn, sealer=mock_sealer)
        with patch("memory_tree.pipeline.digester.call_llm",
                   return_value="LLM fallback summary."):
            result = digester.generate_digest("2026-06-15")

        assert result is not None
        assert result.summary == "LLM fallback summary."

    def test_generate_digest_seals_unsealed_node(self, db_conn):
        """After digest, an unsealed global node gets sealed."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::seal_me",
                      content="Content for the digest.",
                      seq_index=0)
        _setup_global_node(db_conn, "2026-07-20", ["chunk::seal_me"], is_sealed=0)

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            digester.generate_digest("2026-07-20")

        row = db_conn.execute(
            "SELECT is_sealed, digest_text FROM global_tree WHERE node_id = ?",
            ("global::2026-07-20",),
        ).fetchone()
        assert row is not None
        assert row["is_sealed"] == 1
        assert row["digest_text"] is not None

    def test_generate_digest_inserts_daily_digests_row(self, db_conn):
        """generate_digest inserts a row into daily_digests table."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::dd_row",
                      content="Content for daily digests row test.",
                      seq_index=0)
        _setup_global_node(db_conn, "2026-08-01", ["chunk::dd_row"])

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            digester.generate_digest("2026-08-01")

        row = db_conn.execute(
            "SELECT * FROM daily_digests WHERE date = ?",
            ("2026-08-01",),
        ).fetchone()
        assert row is not None
        assert row["node_count"] >= 1
        assert row["entity_count"] == 0  # No entities in test setup
        assert row["summary"] is not None

    def test_generate_digest_returns_digest_result_type(self, db_conn):
        """generate_digest returns a properly typed DigestResult."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::typed",
                      content="Typed result content here.",
                      seq_index=0)
        _setup_global_node(db_conn, "2026-09-10", ["chunk::typed"])

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = digester.generate_digest("2026-09-10")

        assert isinstance(result, DigestResult)
        assert isinstance(result.date, str)
        assert isinstance(result.summary, str)
        assert isinstance(result.entity_count, int)
        assert isinstance(result.top_entities, list)
        assert result.emotional_tone is None or isinstance(result.emotional_tone, str)

    def test_generate_weekly_digest_no_digests(self, db_conn):
        """generate_weekly_digest returns None when no daily digests exist."""
        digester = Digester(db_conn)
        result = digester.generate_weekly_digest("2026-10-01")
        assert result is None

    def test_generate_weekly_digest_invalid_date(self, db_conn):
        """generate_weekly_digest returns None for invalid date format."""
        digester = Digester(db_conn)
        result = digester.generate_weekly_digest("not-a-date")
        assert result is None

    def test_generate_weekly_digest_single_digest(self, db_conn):
        """generate_weekly_digest works with a single daily digest."""
        _setup_daily_digest(db_conn, "2026-11-01",
                            summary="Day one important events.")

        digester = Digester(db_conn)
        result = digester.generate_weekly_digest("2026-11-01")

        assert result is not None
        assert result.date == "weekly::2026-11-01"
        assert "Day one" in result.summary
        assert result.entity_count == 0
        assert result.emotional_tone in ("positive", "negative", "neutral")

    def test_generate_weekly_digest_multiple_digests(self, db_conn):
        """generate_weekly_digest merges up to 7 daily digests."""
        _setup_daily_digest(db_conn, "2026-12-01", summary="Monday events.")
        _setup_daily_digest(db_conn, "2026-12-02", summary="Tuesday updates.")
        _setup_daily_digest(db_conn, "2026-12-03", summary="Wednesday progress.")

        digester = Digester(db_conn)
        result = digester.generate_weekly_digest("2026-12-03")

        assert result is not None
        assert "Monday" in result.summary
        assert "Tuesday" in result.summary
        assert "Wednesday" in result.summary

    def test_generate_weekly_digest_limited_to_7(self, db_conn):
        """generate_weekly_digest only uses up to 7 most recent digests."""
        for i in range(1, 11):
            d = f"2026-12-{i:02d}"
            _setup_daily_digest(db_conn, d, summary=f"Day {i} events.")

        digester = Digester(db_conn)
        result = digester.generate_weekly_digest("2026-12-10")

        assert result is not None
        # Day 10, 9, 8, 7, 6, 5, 4 — Day 3 should be too old
        assert "Day 4" in result.summary
        assert "Day 10" in result.summary
        assert "Day 3" not in result.summary

    def test_generate_weekly_digest_inserts_row(self, db_conn):
        """generate_weekly_digest inserts a row with date='weekly::...'."""
        _setup_daily_digest(db_conn, "2027-01-01", summary="New year digest.")
        _setup_daily_digest(db_conn, "2027-01-02", summary="Day two.")

        digester = Digester(db_conn)
        digester.generate_weekly_digest("2027-01-02")

        row = db_conn.execute(
            "SELECT * FROM daily_digests WHERE date = ?",
            ("weekly::2027-01-02",),
        ).fetchone()
        assert row is not None
        assert row["node_count"] == 2
        assert row["summary"] is not None

    def test_generate_weekly_digest_with_sealer(self, db_conn):
        """generate_weekly_digest uses Sealer for summary when available."""
        _setup_daily_digest(db_conn, "2027-02-01", summary="February content.")

        mock_sealer = MagicMock(spec=Sealer)
        mock_sealer.summarize.return_value = SealResult(
            summary="Weekly sealer summary.", token_count=30, method="llm",
        )

        digester = Digester(db_conn, sealer=mock_sealer)
        result = digester.generate_weekly_digest("2027-02-01")

        assert result is not None
        assert result.summary == "Weekly sealer summary."
        assert mock_sealer.summarize.called

    def test_merge_entity_stats_empty(self, db_conn):
        """_merge_entity_stats returns empty list when no entities exist."""
        digester = Digester(db_conn)
        entities = digester._merge_entity_stats("2027-03-01")
        assert entities == []

    def test_detect_tone_positive(self):
        """_detect_tone returns 'positive' for success-oriented text."""
        digester = Digester(None)
        tone = digester._detect_tone("We achieved great progress and success today.")
        assert tone == "positive"

    def test_detect_tone_negative(self):
        """_detect_tone returns 'negative' for problem-oriented text."""
        digester = Digester(None)
        tone = digester._detect_tone("Critical error: the system crashed and broke.")
        assert tone == "negative"

    def test_detect_tone_neutral(self):
        """_detect_tone returns 'neutral' for balanced text."""
        digester = Digester(None)
        tone = digester._detect_tone("The system processed the request and returned OK.")
        assert tone == "neutral"

    def test_detect_tone_empty(self):
        """_detect_tone returns None for empty text."""
        digester = Digester(None)
        tone = digester._detect_tone("")
        assert tone is None

    def test_detect_tone_none(self):
        """_detect_tone returns None for None text (shouldn't happen but defensive)."""
        digester = Digester(None)
        tone = digester._detect_tone(None)
        assert tone is None

    def test_summarize_no_sealer_no_llm_fallback_truncation(self, db_conn):
        """_summarize falls back to truncation when sealer and LLM are unavailable."""
        digester = Digester(db_conn)
        texts = ["A " * 1000]  # 2000 chars, well over DIGEST_MAX_WORDS (300 words)

        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = digester._summarize("2027-04-01", texts, [])

        # Should be truncated to DIGEST_MAX_WORDS words
        words = result.split()
        assert len(words) <= 300

    def test_summarize_uses_llm_when_no_sealer(self, db_conn):
        """_summarize calls LLM directly when no sealer is available."""
        digester = Digester(db_conn)

        with patch("memory_tree.pipeline.digester.call_llm",
                   return_value="LLM summary text."):
            result = digester._summarize("2027-05-01",
                                         ["Some text content."], [])

        assert result == "LLM summary text."

    def test_summarize_uses_sealer_when_available(self, db_conn):
        """_summarize delegates to sealer when provided."""
        mock_sealer = MagicMock(spec=Sealer)
        mock_sealer.summarize.return_value = SealResult(
            summary="Sealer summary.", token_count=15, method="llm",
        )

        digester = Digester(db_conn, sealer=mock_sealer)
        result = digester._summarize("2027-06-01",
                                     ["Sealer content."], [])

        assert result == "Sealer summary."
        mock_sealer.summarize.assert_called_once()

    def test_generate_digest_entity_stats_integration(self, db_conn):
        """generate_digest with entity data merges entity stats."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::entity_test",
                      content="Project Hermes is progressing well.",
                      seq_index=0)
        # Set created_at to match the date pattern for entity stats query
        db_conn.execute(
            "UPDATE chunks SET created_at = '2027-07-01 12:00:00' "
            "WHERE chunk_id = 'chunk::entity_test'"
        )
        _setup_global_node(db_conn, "2027-07-01", ["chunk::entity_test"])

        # Insert an entity and link it to the chunk
        db_conn.execute(
            """INSERT INTO entities
               (entity_name, entity_type, hotness_score, mention_count, level)
               VALUES ('Hermes', 'project', 1.5, 1, 1)"""
        )
        eid = db_conn.execute(
            "SELECT entity_id FROM entities WHERE entity_name = 'Hermes'"
        ).fetchone()["entity_id"]
        db_conn.execute(
            "INSERT INTO chunk_entities (chunk_id, entity_id, confidence) "
            "VALUES ('chunk::entity_test', ?, 0.8)",
            (eid,),
        )
        db_conn.commit()

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = digester.generate_digest("2027-07-01")

        assert result is not None
        assert len(result.top_entities) == 1  # Hermes entity

    def test_generate_digest_with_top_entities_from_db(self, db_conn):
        """_merge_entity_stats returns entities with correct structure."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::entity_stats",
                      content="Project Alpha is doing great.", seq_index=0)

        # Manually set created_at to match date pattern
        db_conn.execute(
            "UPDATE chunks SET created_at = '2027-08-15 10:00:00' WHERE chunk_id = 'chunk::entity_stats'"
        )

        db_conn.execute(
            """INSERT INTO entities
               (entity_name, entity_type, hotness_score, mention_count, level)
               VALUES ('Alpha', 'project', 2.0, 3, 2)"""
        )
        db_conn.execute(
            """INSERT INTO chunk_entities (chunk_id, entity_id, confidence)
               VALUES ('chunk::entity_stats', 1, 0.9)"""
        )
        db_conn.commit()

        _setup_global_node(db_conn, "2027-08-15", ["chunk::entity_stats"])

        digester = Digester(db_conn)
        entities = digester._merge_entity_stats("2027-08-15")

        assert len(entities) >= 1
        assert entities[0]["name"] == "Alpha"
        assert entities[0]["type"] == "project"
        assert entities[0]["hotness"] == 2.0
        assert entities[0]["mentions"] >= 1
