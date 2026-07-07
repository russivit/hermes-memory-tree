"""Tests for memory_tree.curator — CuratorAgent (Phase 7).

Tests cover:
- find_duplicate_chunks with exact hash matches (SHA-256 via content_hashes table)
- find_duplicate_chunks with near-duplicates (Jaccard similarity)
- find_duplicate_chunks with distinct content (no matches)
- consolidate_duplicates merging entities and dropping leaves
- find_stale_entities finding old / low-hotness entities
- run_curation_cycle returning expected stats dict
- handle_curator_job running without errors
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.curator.curator import CuratorAgent, _jaccard_similarity
from memory_tree.curator.curator_job import handle_curator_job
from memory_tree.utils.hash import content_hash


# ===================================================================
# Fixtures
# ===================================================================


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


def _insert_chunk(conn, chunk_id, content, source_id="source::test",
                  seq_index=0):
    _insert_source(conn, source_id)
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', datetime('now'))""",
        (chunk_id, source_id, seq_index, content, content),
    )
    conn.commit()


def _insert_content_hash(conn, sha256_hash, chunk_id, source_id="source::test"):
    conn.execute(
        """INSERT OR IGNORE INTO content_hashes
           (sha256_hash, chunk_id, source_id, created_at)
           VALUES (?, ?, ?, datetime('now'))""",
        (sha256_hash, chunk_id, source_id),
    )
    conn.commit()


def _insert_leaf(conn, leaf_id, chunk_id, state="admitted",
                 bucket_id=None):
    conn.execute(
        """INSERT OR IGNORE INTO leaves
           (leaf_id, chunk_id, state, bucket_id, entity_ids,
            hotness, created_at, updated_at)
           VALUES (?, ?, ?, ?, '[]', 0.0,
                   datetime('now'), datetime('now'))""",
        (leaf_id, chunk_id, state, bucket_id),
    )
    conn.commit()


def _insert_entity(conn, entity_name, entity_type="topic",
                   hotness_score=1.0, last_mentioned=None):
    conn.execute(
        """INSERT OR IGNORE INTO entities
           (entity_name, entity_type, hotness_score, mention_count,
            last_mentioned, first_seen)
           VALUES (?, ?, ?, 1, ?, datetime('now'))""",
        (entity_name, entity_type, hotness_score,
         last_mentioned or "2026-07-07 12:00:00"),
    )
    conn.commit()
    row = conn.execute(
        "SELECT entity_id FROM entities WHERE entity_name = ?",
        (entity_name,),
    ).fetchone()
    return row["entity_id"] if row else None


def _insert_chunk_entity(conn, chunk_id, entity_id, confidence=0.8):
    conn.execute(
        """INSERT OR IGNORE INTO chunk_entities
           (chunk_id, entity_id, confidence, extracted_at)
           VALUES (?, ?, ?, datetime('now'))""",
        (chunk_id, entity_id, confidence),
    )
    conn.commit()


# ===================================================================
# Tests for _jaccard_similarity helper
# ===================================================================


class TestJaccardSimilarity:
    def test_identical_texts(self):
        """Two identical texts have Jaccard similarity of 1.0."""
        text = "The quick brown fox jumps over the lazy dog"
        sim = _jaccard_similarity(text, text)
        assert sim == pytest.approx(1.0)

    def test_completely_different(self):
        """Completely different texts have Jaccard similarity of 0.0."""
        sim = _jaccard_similarity(
            "The quick brown fox",
            "Completely different content here",
        )
        assert sim == pytest.approx(0.0)

    def test_partial_overlap(self):
        """Partially overlapping texts have Jaccard similarity in (0, 1)."""
        sim = _jaccard_similarity(
            "apple banana cherry",
            "banana cherry date",
        )
        # words: {apple, banana, cherry} ∩ {banana, cherry, date}
        # intersection = {banana, cherry} → 2
        # union = {apple, banana, cherry, date} → 4
        # sim = 2/4 = 0.5
        assert sim == pytest.approx(0.5)

    def test_one_empty(self):
        """One empty text yields 0.0."""
        sim = _jaccard_similarity("", "some words here")
        assert sim == pytest.approx(0.0)

    def test_both_empty(self):
        """Both empty yields 0.0 (empty union)."""
        sim = _jaccard_similarity("", "")
        assert sim == pytest.approx(0.0)

    def test_punctuation_stripped(self):
        """Punctuation is stripped before comparison."""
        sim = _jaccard_similarity(
            "Hello, world!",
            "hello world",
        )
        assert sim == pytest.approx(1.0)

    def test_case_insensitive(self):
        """Comparison is case-insensitive."""
        sim = _jaccard_similarity(
            "HELLO WORLD",
            "hello world",
        )
        assert sim == pytest.approx(1.0)


# ===================================================================
# Tests for CuratorAgent
# ===================================================================


class TestFindDuplicateChunks:
    """Tests for CuratorAgent.find_duplicate_chunks."""

    def test_exact_hash_duplicates(self, db_conn):
        """Exact SHA-256 hash matches produce (similarity=1.0, method='exact_hash')."""
        _insert_chunk(db_conn, "chunk::a", "Same content here")
        _insert_chunk(db_conn, "chunk::b", "Same content here")
        h = content_hash("Same content here")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()

        assert len(pairs) == 1
        p = pairs[0]
        assert p["similarity"] == 1.0
        assert p["method"] == "exact_hash"
        assert {p["chunk_id_a"], p["chunk_id_b"]} == {"chunk::a", "chunk::b"}

    def test_exact_hash_no_duplicates(self, db_conn):
        """Different SHA-256 hashes produce no exact matches."""
        _insert_chunk(db_conn, "chunk::a", "Content A")
        _insert_chunk(db_conn, "chunk::b", "Content B")
        _insert_content_hash(db_conn, content_hash("Content A"), "chunk::a")
        _insert_content_hash(db_conn, content_hash("Content B"), "chunk::b")

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()
        assert len(pairs) == 0

    def test_jaccard_near_duplicates(self, db_conn):
        """Near-duplicate texts above 0.85 threshold produce Jaccard matches."""
        _insert_chunk(db_conn, "chunk::a",
                      "The quick brown fox jumps over the lazy dog near the river")
        _insert_chunk(db_conn, "chunk::b",
                      "The quick brown fox jumps over the lazy dog by the river")

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks(min_similarity=0.85)

        assert len(pairs) == 1
        p = pairs[0]
        assert p["method"] == "jaccard"
        assert p["similarity"] >= 0.85
        assert {p["chunk_id_a"], p["chunk_id_b"]} == {"chunk::a", "chunk::b"}

    def test_jaccard_below_threshold(self, db_conn):
        """Sufficiently different content yields no matches."""
        _insert_chunk(db_conn, "chunk::a",
                      "The quick brown fox jumps over the lazy dog")
        _insert_chunk(db_conn, "chunk::b",
                      "Quantum physics describes the behavior of matter")

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks(min_similarity=0.85)

        assert len(pairs) == 0

    def test_exact_and_jaccard_combined(self, db_conn):
        """Exact hash matches found first, then Jaccard for remaining pairs."""
        _insert_chunk(db_conn, "chunk::a", "Exact match content")
        _insert_chunk(db_conn, "chunk::b", "Exact match content")
        h = content_hash("Exact match content")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        _insert_chunk(db_conn, "chunk::c",
                      "Nearly identical text here with slight variation")
        _insert_chunk(db_conn, "chunk::d",
                      "Nearly identical text here with slight difference")

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks(min_similarity=0.85)

        assert len(pairs) == 2
        methods = {p["method"] for p in pairs}
        assert "exact_hash" in methods
        assert "jaccard" in methods

    def test_no_chunks(self, db_conn):
        """Empty database returns empty list."""
        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()
        assert pairs == []

    def test_single_chunk(self, db_conn):
        """Single chunk returns empty list."""
        _insert_chunk(db_conn, "chunk::a", "Lonely chunk")
        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()
        assert pairs == []


class TestConsolidateDuplicates:
    """Tests for CuratorAgent.consolidate_duplicates."""

    def test_merges_entities(self, db_conn):
        """consolidate_duplicates merges chunk_entities from duplicate to survivor."""
        _insert_chunk(db_conn, "chunk::a", "Content A")
        _insert_chunk(db_conn, "chunk::b", "Content A")
        h = content_hash("Content A")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        eid_foo = _insert_entity(db_conn, "Foo", "topic")
        eid_bar = _insert_entity(db_conn, "Bar", "person")
        _insert_chunk_entity(db_conn, "chunk::a", eid_foo)
        _insert_chunk_entity(db_conn, "chunk::b", eid_bar)

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()
        assert len(pairs) == 1

        count = curator.consolidate_duplicates(pairs)
        assert count == 1

        # Survivor should have both entities now
        surv_entities = db_conn.execute(
            "SELECT entity_id FROM chunk_entities WHERE chunk_id = 'chunk::a'"
        ).fetchall()
        surv_ids = {r["entity_id"] for r in surv_entities}
        assert eid_foo in surv_ids
        assert eid_bar in surv_ids

    def test_marks_duplicate_leaves_dropped(self, db_conn):
        """Leaves referencing the duplicate chunk get marked 'dropped' and relinked."""
        _insert_chunk(db_conn, "chunk::a", "Duplicate content")
        _insert_chunk(db_conn, "chunk::b", "Duplicate content")
        h = content_hash("Duplicate content")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        _insert_leaf(db_conn, "leaf::001", "chunk::a", state="admitted")
        _insert_leaf(db_conn, "leaf::002", "chunk::b", state="admitted")

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()
        curator.consolidate_duplicates(pairs)

        # Duplicate leaf should be dropped and relinked to survivor
        leaf_row = db_conn.execute(
            "SELECT chunk_id, state FROM leaves WHERE leaf_id = 'leaf::002'"
        ).fetchone()
        assert leaf_row is not None
        assert leaf_row["state"] == "dropped"
        assert leaf_row["chunk_id"] == "chunk::a"  # relinked

        # Survivor leaf should remain
        surv_leaf = db_conn.execute(
            "SELECT state FROM leaves WHERE leaf_id = 'leaf::001'"
        ).fetchone()
        assert surv_leaf is not None
        assert surv_leaf["state"] == "admitted"

    def test_adds_provenance_records(self, db_conn):
        """Consolidation creates provenance records for survivor and duplicate."""
        _insert_chunk(db_conn, "chunk::a", "Provenance test")
        _insert_chunk(db_conn, "chunk::b", "Provenance test")
        h = content_hash("Provenance test")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()
        curator.consolidate_duplicates(pairs)

        # Check provenance records exist
        prov_rows = db_conn.execute(
            "SELECT operation, chunk_id FROM provenance ORDER BY id"
        ).fetchall()
        operations = [(r["operation"], r["chunk_id"]) for r in prov_rows]
        # Should have at least: consolidate_duplicate, consolidated_into, absorbed_duplicate
        ops_set = {op for op, _ in operations}
        assert "consolidated_into" in ops_set
        assert "absorbed_duplicate" in ops_set

    def test_no_pairs(self, db_conn):
        """consolidate_duplicates with an empty list returns 0."""
        curator = CuratorAgent(db_conn)
        count = curator.consolidate_duplicates([])
        assert count == 0

    def test_idempotent_consolidation(self, db_conn):
        """Running consolidate twice on same pairs does not duplicate entities."""
        _insert_chunk(db_conn, "chunk::a", "Idempotent content")
        _insert_chunk(db_conn, "chunk::b", "Idempotent content")
        h = content_hash("Idempotent content")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        eid = _insert_entity(db_conn, "TestEntity", "topic")
        _insert_chunk_entity(db_conn, "chunk::a", eid)
        _insert_chunk_entity(db_conn, "chunk::b", eid)

        curator = CuratorAgent(db_conn)
        pairs = curator.find_duplicate_chunks()
        count1 = curator.consolidate_duplicates(pairs)

        # Second consolidation should also work (already-processed chunks skipped)
        count2 = curator.consolidate_duplicates(pairs)
        assert count1 == 1
        assert count2 == 0  # duplicate already processed


class TestFindStaleEntities:
    """Tests for CuratorAgent.find_stale_entities."""

    def test_finds_low_hotness_entities(self, db_conn):
        """Entities below HOTNESS_PRUNE_THRESHOLD are found as stale."""
        _insert_entity(db_conn, "ColdEntity", "topic",
                       hotness_score=0.001)
        _insert_entity(db_conn, "HotEntity", "topic",
                       hotness_score=5.0)

        curator = CuratorAgent(db_conn)
        stale = curator.find_stale_entities(days_threshold=7)

        names = {e["entity_name"] for e in stale}
        assert "ColdEntity" in names
        assert "HotEntity" not in names

    def test_finds_old_entities(self, db_conn):
        """Entities not mentioned in days_threshold days are found as stale."""
        from datetime import datetime, timedelta, timezone

        old_date = (
            datetime.now(timezone.utc) - timedelta(days=14)
        ).strftime("%Y-%m-%d %H:%M:%S")

        _insert_entity(db_conn, "OldEntity", "topic",
                       hotness_score=3.0, last_mentioned=old_date)
        _insert_entity(db_conn, "RecentEntity", "topic",
                       hotness_score=3.0,
                       last_mentioned="2026-07-07 12:00:00")

        curator = CuratorAgent(db_conn)
        stale = curator.find_stale_entities(days_threshold=7)

        names = {e["entity_name"] for e in stale}
        assert "OldEntity" in names
        assert "RecentEntity" not in names

    def test_returns_correct_structure(self, db_conn):
        """Stale entity dicts contain expected keys."""
        _insert_entity(db_conn, "StaleOne", "topic",
                       hotness_score=0.005)

        curator = CuratorAgent(db_conn)
        stale = curator.find_stale_entities()

        assert len(stale) >= 1
        entry = stale[0]
        assert "entity_id" in entry
        assert "entity_name" in entry
        assert "hotness_score" in entry
        assert "days_since_mention" in entry

    def test_no_stale_entities(self, db_conn):
        """All entities fresh and hot => empty stale list."""
        _insert_entity(db_conn, "FreshOne", "person",
                       hotness_score=10.0,
                       last_mentioned="2026-07-07 12:00:00")
        _insert_entity(db_conn, "FreshTwo", "topic",
                       hotness_score=5.0,
                       last_mentioned="2026-07-07 12:00:00")

        curator = CuratorAgent(db_conn)
        stale = curator.find_stale_entities(days_threshold=7)
        assert stale == []


class TestConsolidateStaleEntities:
    """Tests for CuratorAgent.consolidate_stale_entities."""

    def test_calls_decay_all(self, db_conn):
        """consolidate_stale_entities delegates to HotnessTracker.decay_all()."""
        _insert_entity(db_conn, "PruneMe", "topic",
                       hotness_score=10.0)

        curator = CuratorAgent(db_conn)
        # Decay many times to push entity below threshold
        for _ in range(5):
            curator.consolidate_stale_entities([])

        entity = db_conn.execute(
            "SELECT hotness_score FROM entities WHERE entity_name = 'PruneMe'"
        ).fetchone()
        if entity:
            assert entity["hotness_score"] < 10.0


class TestRunCurationCycle:
    """Tests for CuratorAgent.run_curation_cycle."""

    def test_returns_stats_dict(self, db_conn):
        """run_curation_cycle returns dict with expected keys."""
        _insert_chunk(db_conn, "chunk::a", "Some content here")
        _insert_chunk(db_conn, "chunk::b", "Different content here")

        curator = CuratorAgent(db_conn)
        result = curator.run_curation_cycle(consolidate=False)

        assert isinstance(result, dict)
        assert "duplicates_found" in result
        assert "consolidated" in result
        assert "stale_found" in result
        assert "pruned" in result
        assert "duration_ms" in result
        assert result["duration_ms"] >= 0

    def test_consolidate_false_no_modifications(self, db_conn):
        """With consolidate=False, nothing is modified."""
        _insert_chunk(db_conn, "chunk::a", "Same content here")
        _insert_chunk(db_conn, "chunk::b", "Same content here")
        h = content_hash("Same content here")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        _insert_leaf(db_conn, "leaf::001", "chunk::a")
        _insert_leaf(db_conn, "leaf::002", "chunk::b")

        curator = CuratorAgent(db_conn)
        result = curator.run_curation_cycle(consolidate=False)

        assert result["duplicates_found"] >= 1
        assert result["consolidated"] == 0

        # Leaves should not have been modified
        leaf_b = db_conn.execute(
            "SELECT state FROM leaves WHERE leaf_id = 'leaf::002'"
        ).fetchone()
        assert leaf_b["state"] != "dropped"

    def test_consolidate_true_modifies(self, db_conn):
        """With consolidate=True, duplicates are consolidated."""
        _insert_chunk(db_conn, "chunk::a", "Same content here")
        _insert_chunk(db_conn, "chunk::b", "Same content here")
        h = content_hash("Same content here")
        _insert_content_hash(db_conn, h, "chunk::a")
        _insert_content_hash(db_conn, h, "chunk::b")

        _insert_leaf(db_conn, "leaf::001", "chunk::a")
        _insert_leaf(db_conn, "leaf::002", "chunk::b")

        curator = CuratorAgent(db_conn)
        result = curator.run_curation_cycle(consolidate=True)

        assert result["duplicates_found"] >= 1
        assert result["consolidated"] >= 1

        # Leaf for duplicate should be marked dropped
        leaf_b = db_conn.execute(
            "SELECT state FROM leaves WHERE leaf_id = 'leaf::002'"
        ).fetchone()
        assert leaf_b is not None
        assert leaf_b["state"] == "dropped"


# ===================================================================
# Tests for handle_curator_job
# ===================================================================


class TestHandleCuratorJob:
    """Tests for curator_job.handle_curator_job."""

    def test_runs_without_error(self, db_conn):
        """handle_curator_job runs without raising exceptions."""
        # Use a temporary file path because handle_curator_job creates
        # its own connection. We patch it to use our in-memory conn.
        # Instead, test via the function with an in-memory path.
        _insert_chunk(db_conn, "chunk::a", "Some content")
        _insert_chunk(db_conn, "chunk::b", "Different content")

        # We'll use monkeypatching to redirect the DB connection
        import memory_tree.curator.curator_job as cj_module
        from unittest.mock import patch

        with patch.object(cj_module, "get_connection", return_value=db_conn):
            result = handle_curator_job({"consolidate": False})

        assert isinstance(result, dict)
        assert "duplicates_found" in result
        assert "duration_ms" in result
        assert result["duration_ms"] >= 0

    def test_handles_errors_gracefully(self):
        """handle_curator_job returns an error dict on exception."""
        from memory_tree.curator import curator_job as cj_module
        from unittest.mock import patch

        def broken_conn(*args, **kwargs):
            raise RuntimeError("DB connection failed")

        with patch.object(cj_module, "get_connection", broken_conn):
            result = handle_curator_job({})

        assert isinstance(result, dict)
        assert "error" in result
        assert result["error"] == "DB connection failed"
