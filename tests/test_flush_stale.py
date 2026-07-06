"""Tests for memory_tree.queue.flush_stale — handle_flush_stale (Phase 4)."""

import json
import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.config import (
    BUFFER_MAX_AGE_SECONDS,
    CHUNK_RETENTION_DAYS,
    HOTNESS_PRUNE_THRESHOLD,
)
from memory_tree.queue.flush_stale import (
    handle_flush_stale,
    _seal_stale_buckets,
    _prune_old_chunks,
    _prune_cold_entities,
)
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
        kind="flush_stale",
        payload=json.dumps(payload_dict),
    )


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
    """Insert a chunk with optional explicit created_at (to avoid FTS5 issues)."""
    if created_at:
        conn.execute(
            f"""INSERT INTO chunks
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


def _insert_bucket(conn, bucket_id, tree_kind="source", tree_key="test",
                   level=0, seq=0, is_sealed=0, created_at_delta=0):
    """Insert a bucket with an optional time offset (negative = past)."""
    if created_at_delta >= 0:
        created_at = "datetime('now')"
    else:
        created_at = f"datetime('now', '{created_at_delta} seconds')"

    conn.execute(
        f"""INSERT OR IGNORE INTO buckets
           (bucket_id, tree_kind, tree_key, level, seq,
            leaf_count, is_sealed, created_at)
           VALUES (?, ?, ?, ?, ?, 1, ?, {created_at})""",
        (bucket_id, tree_kind, tree_key, level, seq, is_sealed),
    )
    conn.commit()


def _insert_entity(conn, name, hotness=1.0):
    """Insert a test entity."""
    conn.execute(
        """INSERT OR REPLACE INTO entities
           (entity_name, entity_type, hotness_score, mention_count, level)
           VALUES (?, 'topic', ?, 1, 1)""",
        (name, hotness),
    )
    conn.commit()


# ===================================================================
# TestSealStaleBuckets
# ===================================================================

class TestSealStaleBuckets:
    """Tests for _seal_stale_buckets — sealing old unsealed buckets."""

    def test_seals_stale_bucket(self, db_conn):
        """Seals an unsealed bucket past BUFFER_MAX_AGE_SECONDS."""
        _insert_bucket(db_conn, "bucket::stale", is_sealed=0,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 100)

        count = _seal_stale_buckets(db_conn)
        assert count == 1

        row = db_conn.execute(
            "SELECT is_sealed FROM buckets WHERE bucket_id = 'bucket::stale'"
        ).fetchone()
        assert row["is_sealed"] == 1

    def test_does_not_seal_fresh_bucket(self, db_conn):
        """Does not seal a bucket created within BUFFER_MAX_AGE_SECONDS."""
        _insert_bucket(db_conn, "bucket::fresh", is_sealed=0,
                       created_at_delta=0)

        count = _seal_stale_buckets(db_conn)
        assert count == 0

        row = db_conn.execute(
            "SELECT is_sealed FROM buckets WHERE bucket_id = 'bucket::fresh'"
        ).fetchone()
        assert row["is_sealed"] == 0

    def test_seals_only_stale_not_fresh(self, db_conn):
        """Seals stale bucket but leaves fresh buckets alone."""
        _insert_bucket(db_conn, "bucket::stale1", is_sealed=0,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 200)
        _insert_bucket(db_conn, "bucket::fresh1", is_sealed=0,
                       created_at_delta=0)
        _insert_bucket(db_conn, "bucket::stale2", is_sealed=0,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 300)
        _insert_bucket(db_conn, "bucket::fresh2", is_sealed=0,
                       created_at_delta=-100)  # Not yet stale

        count = _seal_stale_buckets(db_conn)
        assert count == 2

        assert db_conn.execute(
            "SELECT is_sealed FROM buckets WHERE bucket_id = 'bucket::stale1'"
        ).fetchone()["is_sealed"] == 1
        assert db_conn.execute(
            "SELECT is_sealed FROM buckets WHERE bucket_id = 'bucket::fresh1'"
        ).fetchone()["is_sealed"] == 0
        assert db_conn.execute(
            "SELECT is_sealed FROM buckets WHERE bucket_id = 'bucket::stale2'"
        ).fetchone()["is_sealed"] == 1

    def test_skips_already_sealed(self, db_conn):
        """Does not seal buckets already marked as sealed."""
        _insert_bucket(db_conn, "bucket::already_sealed", is_sealed=1,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 500)

        count = _seal_stale_buckets(db_conn)
        assert count == 0

    def test_no_stale_buckets(self, db_conn):
        """Returns 0 when no stale buckets exist."""
        count = _seal_stale_buckets(db_conn)
        assert count == 0

    def test_mixed_sealed_and_unsealed(self, db_conn):
        """Only unsealed stale buckets are sealed."""
        _insert_bucket(db_conn, "bucket::old_unsealed", is_sealed=0,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 600)
        _insert_bucket(db_conn, "bucket::old_sealed", is_sealed=1,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 600)
        _insert_bucket(db_conn, "bucket::new_unsealed", is_sealed=0,
                       created_at_delta=0)

        count = _seal_stale_buckets(db_conn)
        assert count == 1  # Only old_unsealed

    def test_seals_all_tree_kinds(self, db_conn):
        """Seals stale buckets of all tree kinds (source, topic, global)."""
        _insert_bucket(db_conn, "bucket::source", tree_kind="source",
                       is_sealed=0, created_at_delta=-BUFFER_MAX_AGE_SECONDS - 100)
        _insert_bucket(db_conn, "bucket::topic", tree_kind="topic",
                       is_sealed=0, created_at_delta=-BUFFER_MAX_AGE_SECONDS - 100)
        _insert_bucket(db_conn, "bucket::global", tree_kind="global",
                       is_sealed=0, created_at_delta=-BUFFER_MAX_AGE_SECONDS - 100)

        count = _seal_stale_buckets(db_conn)
        assert count == 3


# ===================================================================
# TestPruneOldChunks
# ===================================================================

class TestPruneOldChunks:
    """Tests for _prune_old_chunks — deleting old chunks."""

    def test_prunes_old_chunks(self, db_conn):
        """Deletes chunks older than CHUNK_RETENTION_DAYS."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::old", seq_index=0,
                      created_at=f"-{CHUNK_RETENTION_DAYS + 1} days")
        # Drop FTS to avoid content-sync corruption with in-memory DB
        db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
        db_conn.commit()

        count = _prune_old_chunks(db_conn)
        assert count == 1

        row = db_conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = 'chunk::old'"
        ).fetchone()
        assert row is None

    def test_keeps_recent_chunks(self, db_conn):
        """Keeps chunks within CHUNK_RETENTION_DAYS."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::recent")

        count = _prune_old_chunks(db_conn)
        assert count == 0

        row = db_conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = 'chunk::recent'"
        ).fetchone()
        assert row is not None

    def test_empty_database(self, db_conn):
        """Returns 0 when no chunks exist."""
        count = _prune_old_chunks(db_conn)
        assert count == 0

    def test_prunes_only_old_chunks(self, db_conn):
        """Only chunks beyond retention are removed."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::keep", seq_index=0)
        _insert_chunk(db_conn, "chunk::old1", seq_index=1,
                      created_at=f"-{CHUNK_RETENTION_DAYS + 1} days")
        _insert_chunk(db_conn, "chunk::old2", seq_index=2,
                      created_at=f"-{CHUNK_RETENTION_DAYS + 1} days")
        # Drop FTS to avoid content-sync corruption with in-memory DB
        db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
        db_conn.commit()

        count = _prune_old_chunks(db_conn)
        assert count == 2

        assert db_conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = 'chunk::keep'"
        ).fetchone() is not None
        assert db_conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = 'chunk::old1'"
        ).fetchone() is None
        assert db_conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = 'chunk::old2'"
        ).fetchone() is None

    def test_cascade_deletes_leaves(self, db_conn):
        """Deleting old chunks also deletes associated leaves."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::cascade", seq_index=0,
                      created_at=f"-{CHUNK_RETENTION_DAYS + 2} days")

        # Insert a leaf linked to this chunk
        db_conn.execute(
            """INSERT OR IGNORE INTO leaves
               (leaf_id, chunk_id, state, created_at, updated_at)
               VALUES ('leaf::cascade', 'chunk::cascade', 'sealed',
                       datetime('now'), datetime('now'))"""
        )
        # Drop FTS to avoid content-sync corruption with in-memory DB
        db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
        db_conn.commit()

        _prune_old_chunks(db_conn)

        leaf = db_conn.execute(
            "SELECT * FROM leaves WHERE leaf_id = 'leaf::cascade'"
        ).fetchone()
        assert leaf is None

    def test_tolerates_missing_fts_table(self, db_conn):
        """FTS deletion failure does not prevent chunk deletion."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::no_fts", seq_index=0,
                      created_at=f"-{CHUNK_RETENTION_DAYS + 3} days")

        # Drop FTS table to simulate corruption
        db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
        db_conn.commit()

        # Should not raise
        count = _prune_old_chunks(db_conn)
        assert count == 1


# ===================================================================
# TestPruneColdEntities
# ===================================================================

class TestPruneColdEntities:
    """Tests for _prune_cold_entities — removing low-hotness entities."""

    def test_prunes_cold_entity(self, db_conn):
        """Deletes entities with hotness below HOTNESS_PRUNE_THRESHOLD."""
        _insert_entity(db_conn, "ColdEntity", 0.001)

        count = _prune_cold_entities(db_conn)
        assert count == 1

        row = db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'ColdEntity'"
        ).fetchone()
        assert row is None

    def test_keeps_hot_entity(self, db_conn):
        """Keeps entities with hotness >= HOTNESS_PRUNE_THRESHOLD."""
        _insert_entity(db_conn, "HotEntity", HOTNESS_PRUNE_THRESHOLD)

        count = _prune_cold_entities(db_conn)
        assert count == 0

        row = db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'HotEntity'"
        ).fetchone()
        assert row is not None

    def test_keeps_exactly_at_threshold(self, db_conn):
        """Entity at exactly HOTNESS_PRUNE_THRESHOLD is kept."""
        _insert_entity(db_conn, "ThresholdEntity", HOTNESS_PRUNE_THRESHOLD)

        count = _prune_cold_entities(db_conn)
        assert count == 0

    def test_no_entities(self, db_conn):
        """Returns 0 when no entities exist."""
        count = _prune_cold_entities(db_conn)
        assert count == 0

    def test_removes_only_cold_not_hot(self, db_conn):
        """Only entities below threshold are removed."""
        _insert_entity(db_conn, "Cold1", 0.001)
        _insert_entity(db_conn, "Warm", 0.5)
        _insert_entity(db_conn, "Cold2", 0.0005)
        _insert_entity(db_conn, "Hot", 2.0)

        count = _prune_cold_entities(db_conn)
        assert count == 2

        assert db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'Warm'"
        ).fetchone() is not None
        assert db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'Hot'"
        ).fetchone() is not None
        assert db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'Cold1'"
        ).fetchone() is None
        assert db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'Cold2'"
        ).fetchone() is None

    def test_cascade_deletes_chunk_entities(self, db_conn):
        """Deleting a cold entity also deletes its chunk_entity references."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::ce_test")

        _insert_entity(db_conn, "CascadeEntity", 0.001)
        entity = db_conn.execute(
            "SELECT entity_id FROM entities WHERE entity_name = 'CascadeEntity'"
        ).fetchone()

        db_conn.execute(
            """INSERT INTO chunk_entities (chunk_id, entity_id, confidence)
               VALUES ('chunk::ce_test', ?, 0.5)""",
            (entity["entity_id"],),
        )
        db_conn.commit()

        count = _prune_cold_entities(db_conn)
        assert count == 1

        ce_row = db_conn.execute(
            "SELECT * FROM chunk_entities WHERE entity_id = ?",
            (entity["entity_id"],),
        ).fetchone()
        assert ce_row is None

    def test_cascade_does_not_affect_other_entities(self, db_conn):
        """Other entities' chunk_entity references remain intact."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::keep_ref")

        _insert_entity(db_conn, "KeepEntity", 1.0)
        _insert_entity(db_conn, "RemoveEntity", 0.001)

        keep = db_conn.execute(
            "SELECT entity_id FROM entities WHERE entity_name = 'KeepEntity'"
        ).fetchone()
        remove = db_conn.execute(
            "SELECT entity_id FROM entities WHERE entity_name = 'RemoveEntity'"
        ).fetchone()

        db_conn.execute(
            "INSERT INTO chunk_entities (chunk_id, entity_id, confidence) VALUES ('chunk::keep_ref', ?, 0.8)",
            (keep["entity_id"],),
        )
        db_conn.execute(
            "INSERT INTO chunk_entities (chunk_id, entity_id, confidence) VALUES ('chunk::keep_ref', ?, 0.2)",
            (remove["entity_id"],),
        )
        db_conn.commit()

        _prune_cold_entities(db_conn)

        # KeepEntity's reference should still exist
        ce_keep = db_conn.execute(
            "SELECT * FROM chunk_entities WHERE entity_id = ?",
            (keep["entity_id"],),
        ).fetchone()
        assert ce_keep is not None


# ===================================================================
# TestHandleFlushStale
# ===================================================================

class TestHandleFlushStale:
    """Integration tests for handle_flush_stale — the top-level handler."""

    def test_handle_flush_stale_success(self, db_conn):
        """handle_flush_stale returns True even when nothing needs flushing."""
        job = _make_job({})
        result = handle_flush_stale(job, db_conn)
        assert result is True

    def test_handle_flush_stale_with_stale_buckets(self, db_conn):
        """handle_flush_stale seals stale buckets."""
        _insert_bucket(db_conn, "bucket::handle_stale", is_sealed=0,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 200)

        job = _make_job({})
        result = handle_flush_stale(job, db_conn)
        assert result is True

        row = db_conn.execute(
            "SELECT is_sealed FROM buckets WHERE bucket_id = 'bucket::handle_stale'"
        ).fetchone()
        assert row["is_sealed"] == 1

    def test_handle_flush_stale_with_old_chunks(self, db_conn):
        """handle_flush_stale prunes old chunks."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::flush_old", seq_index=0,
                      created_at=f"-{CHUNK_RETENTION_DAYS + 5} days")

        job = _make_job({})
        # Drop FTS table before calling handler (in-memory FTS5 content-sync issue)
        db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
        db_conn.commit()
        result = handle_flush_stale(job, db_conn)
        assert result is True

        row = db_conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = 'chunk::flush_old'"
        ).fetchone()
        assert row is None

    def test_handle_flush_stale_with_cold_entities(self, db_conn):
        """handle_flush_stale prunes cold entities."""
        _insert_entity(db_conn, "FrozenEntity", 0.0001)

        job = _make_job({})
        result = handle_flush_stale(job, db_conn)
        assert result is True

        row = db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'FrozenEntity'"
        ).fetchone()
        assert row is None

    def test_handle_flush_stale_full_cleanup(self, db_conn):
        """handle_flush_stale handles all three cleanup tasks at once."""
        # Stale bucket
        _insert_bucket(db_conn, "bucket::cleanup_stale", is_sealed=0,
                       created_at_delta=-BUFFER_MAX_AGE_SECONDS - 300)
        # Old chunk
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::cleanup_old", seq_index=0,
                      created_at=f"-{CHUNK_RETENTION_DAYS + 7} days")
        # Cold entity
        _insert_entity(db_conn, "FrigidEntity", 0.00001)
        # Drop FTS to avoid content-sync corruption with in-memory DB
        db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
        db_conn.commit()

        job = _make_job({})
        result = handle_flush_stale(job, db_conn)
        assert result is True

        # Verify all cleaned
        assert db_conn.execute(
            "SELECT is_sealed FROM buckets WHERE bucket_id = 'bucket::cleanup_stale'"
        ).fetchone()["is_sealed"] == 1
        assert db_conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = 'chunk::cleanup_old'"
        ).fetchone() is None
        assert db_conn.execute(
            "SELECT * FROM entities WHERE entity_name = 'FrigidEntity'"
        ).fetchone() is None

    def test_handle_flush_stale_exception(self, db_conn):
        """Returns False when an exception occurs during flush."""
        # Corrupt the db to cause an error
        db_conn.execute("DROP TABLE IF EXISTS buckets")

        job = _make_job({})
        result = handle_flush_stale(job, db_conn)
        assert result is False

    def test_handle_flush_stale_different_job_ids(self, db_conn):
        """Handler works with various job_id values."""
        for jid in [5, 99, 123]:
            job = _make_job({}, job_id=jid)
            result = handle_flush_stale(job, db_conn)
            assert result is True

    def test_handle_flush_stale_large_payload(self, db_conn):
        """Handler ignores extra payload fields but still succeeds."""
        job = _make_job({
            "date": "2026-01-01",
            "force": True,
            "batch_size": 100,
            "dry_run": False,
        })
        result = handle_flush_stale(job, db_conn)
        assert result is True
