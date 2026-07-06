"""Tests for memory_tree.queue.digest_daily — handle_digest_daily (Phase 4)."""

import json
import sqlite3
from unittest.mock import patch, MagicMock

import pytest

from memory_tree.db import init_db
from memory_tree.pipeline.digester import Digester, DigestResult
from memory_tree.queue.digest_daily import handle_digest_daily
from memory_tree.queue.job import Job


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

def _make_job(payload_dict, job_id=1):
    return Job(
        job_id=job_id,
        kind="digest_daily",
        payload=json.dumps(payload_dict),
    )


def _setup_minimal_global_node(conn, date):
    """Insert a minimal global node with one chunk for digest testing."""
    nid = f"global::{date}"
    conn.execute(
        """INSERT OR REPLACE INTO global_tree
           (node_id, date, level, chunk_ids, token_count, created_at)
           VALUES (?, ?, 0, ?, 50, datetime('now'))""",
        (nid, date, json.dumps(["chunk::digest_001"])),
    )
    # Insert source and chunk
    conn.execute(
        """INSERT OR IGNORE INTO sources
           (source_id, source_type, title, ingested_at)
           VALUES ('source::digest', 'test', 'Digest Source', datetime('now'))"""
    )
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES ('chunk::digest_001', 'source::digest', 0,
                   'Test chunk content for daily digest generation.',
                   'Test chunk content for daily digest generation.',
                   10, 0.5, 'en', datetime('now'))"""
    )
    conn.commit()


# ===================================================================
# TestHandleDigestDaily
# ===================================================================

class TestHandleDigestDaily:
    """Tests for handle_digest_daily — the digest_daily job handler."""

    def test_no_date_in_payload(self, db_conn):
        """Returns False when payload has no 'date' key."""
        job = _make_job({"other_key": "value"})
        result = handle_digest_daily(job, db_conn, Digester(db_conn))
        assert result is False

    def test_empty_date_in_payload(self, db_conn):
        """Returns False when date is an empty string."""
        job = _make_job({"date": ""})
        result = handle_digest_daily(job, db_conn, Digester(db_conn))
        assert result is False

    def test_date_not_found_in_global_tree(self, db_conn):
        """Returns False when no global node exists for the date."""
        job = _make_job({"date": "2099-12-31"})
        result = handle_digest_daily(job, db_conn, Digester(db_conn))
        assert result is False

    def test_successful_digest_generation(self, db_conn):
        """Returns True when digest is generated successfully."""
        _setup_minimal_global_node(db_conn, "2026-03-15")
        job = _make_job({"date": "2026-03-15"})

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = handle_digest_daily(job, db_conn, digester)

        assert result is True

    def test_digest_result_logged_in_global_tree(self, db_conn):
        """After successful handle, global node gets sealed with digest_text."""
        _setup_minimal_global_node(db_conn, "2026-04-01")
        job = _make_job({"date": "2026-04-01"})

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            handle_digest_daily(job, db_conn, digester)

        node = db_conn.execute(
            "SELECT is_sealed, digest_text FROM global_tree WHERE node_id = ?",
            ("global::2026-04-01",),
        ).fetchone()
        assert node is not None
        # digester seals unsealed nodes after a successful digest
        assert node["is_sealed"] == 1
        assert node["digest_text"] is not None

    def test_multiple_dates_handled(self, db_conn):
        """Handler works correctly for multiple dates sequentially."""
        dates = ["2026-05-01", "2026-05-02", "2026-05-03"]
        # Insert separate chunks for each date
        for i, d in enumerate(dates):
            chunk_id = f"chunk::digest_{d}"
            nid = f"global::{d}"
            db_conn.execute(
                """INSERT OR IGNORE INTO sources
                   (source_id, source_type, title, ingested_at)
                   VALUES (?, 'test', 'Digest Source', datetime('now'))""",
                (f"source::digest_{d}",),
            )
            db_conn.execute(
                f"""INSERT INTO chunks
                   (chunk_id, source_id, seq_index, content, canonicalized,
                    token_count, score_fast, language, created_at)
                   VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', datetime('now'))""",
                (chunk_id, f"source::digest_{d}", 0,
                 f"Content for date {d}", f"Content for date {d}"),
            )
            db_conn.execute(
                """INSERT OR REPLACE INTO global_tree
                   (node_id, date, level, chunk_ids, token_count, created_at)
                   VALUES (?, ?, 0, ?, 50, datetime('now'))""",
                (nid, d, json.dumps([chunk_id])),
            )
        db_conn.commit()

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            for d in dates:
                job = _make_job({"date": d}, job_id=dates.index(d) + 1)
                result = handle_digest_daily(job, db_conn, digester)
                assert result is True

        # Verify daily_digests rows were created
        for d in dates:
            row = db_conn.execute(
                "SELECT date, summary FROM daily_digests WHERE date = ?", (d,)
            ).fetchone()
            assert row is not None, f"No digest for {d}"

    def test_handle_digest_daily_with_mocked_digester(self, db_conn):
        """Handler works with a fully mocked Digester."""
        _setup_minimal_global_node(db_conn, "2026-06-01")
        job = _make_job({"date": "2026-06-01"})

        mock_digester = MagicMock(spec=Digester)
        mock_digester.generate_digest.return_value = DigestResult(
            date="2026-06-01",
            summary="Mocked daily summary.",
            entity_count=3,
            top_entities=[{"name": "Test", "hotness": 1.0}],
            emotional_tone="neutral",
        )

        result = handle_digest_daily(job, db_conn, mock_digester)
        assert result is True
        mock_digester.generate_digest.assert_called_once_with("2026-06-01")

    def test_handle_digest_daily_digester_returns_none(self, db_conn):
        """Returns False when digester returns None (no data for date)."""
        _setup_minimal_global_node(db_conn, "2026-07-01")
        job = _make_job({"date": "2026-07-01"})

        # Override chunk_ids to empty so generate_digest returns None
        db_conn.execute(
            "UPDATE global_tree SET chunk_ids = '[]' WHERE node_id = 'global::2026-07-01'"
        )
        db_conn.commit()

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = handle_digest_daily(job, db_conn, digester)

        assert result is False

    def test_handle_digest_daily_exception_handling(self, db_conn):
        """Returns False when digester raises an exception."""
        _setup_minimal_global_node(db_conn, "2026-08-01")
        job = _make_job({"date": "2026-08-01"})

        mock_digester = MagicMock(spec=Digester)
        mock_digester.generate_digest.side_effect = Exception("Digester crash")

        result = handle_digest_daily(job, db_conn, mock_digester)
        assert result is False

    def test_handle_digest_daily_different_job_ids(self, db_conn):
        """Handler works correctly with different job_id values."""
        _setup_minimal_global_node(db_conn, "2026-09-01")

        for jid in [10, 42, 99]:
            job = _make_job({"date": "2026-09-01"}, job_id=jid)
            digester = Digester(db_conn)
            with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
                result = handle_digest_daily(job, db_conn, digester)
            assert result is True

    def test_handle_digest_daily_job_payload_dict(self, db_conn):
        """Handler reads date from job.payload_dict."""
        _setup_minimal_global_node(db_conn, "2026-10-01")
        job = _make_job({"date": "2026-10-01", "extra_field": "ignored"})

        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = handle_digest_daily(job, db_conn, digester)

        assert result is True

    def test_handle_digest_daily_sealed_node_stays_sealed(self, db_conn):
        """When global tree node is already sealed, digest still runs."""
        _setup_minimal_global_node(db_conn, "2026-11-01")
        # Pre-seal the node
        db_conn.execute(
            "UPDATE global_tree SET is_sealed = 1 WHERE node_id = 'global::2026-11-01'"
        )
        db_conn.commit()

        job = _make_job({"date": "2026-11-01"})
        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = handle_digest_daily(job, db_conn, digester)

        # Even though already sealed, digest works because generate_digest
        # builds a summary from chunks, not from sealed status
        assert result is True

    def test_handle_digest_daily_no_source_or_chunk_exists(self, db_conn):
        """Handler returns False when chunks referenced don't exist in DB."""
        # Only insert the global node reference — no actual chunk row
        db_conn.execute(
            """INSERT INTO global_tree
               (node_id, date, level, chunk_ids, token_count, created_at)
               VALUES ('global::2099-01-01', '2099-01-01', 0, '["ghost::chunk"]', 10, datetime('now'))"""
        )
        db_conn.commit()

        job = _make_job({"date": "2099-01-01"})
        digester = Digester(db_conn)
        with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
            result = handle_digest_daily(job, db_conn, digester)

        assert result is False  # No chunk content found
