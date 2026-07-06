"""Tests for memory_tree.queue.extract_chunk — entity extraction and job handler."""

import json
import sqlite3
from unittest.mock import patch

import pytest

from memory_tree.db import init_db
from memory_tree.queue.extract_chunk import (
    EntityCandidate,
    _extract_via_regex,
    extract_entities_from_text,
    handle_extract_chunk,
)
from memory_tree.queue.job import Job
from memory_tree.trees.hotness import HotnessTracker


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


def _insert_chunk(conn, chunk_id, source_id="source::test", content="Some meaningful content here.", seq_index=0):
    conn.execute(
        """INSERT OR IGNORE INTO chunks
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


def _make_job(payload_dict):
    return Job(
        job_id=1,
        kind="extract_chunk",
        payload=json.dumps(payload_dict),
    )


# ===================================================================
# TestExtractEntitiesFromText — regex fallback (no LLM)
# ===================================================================

class TestExtractEntitiesFromText:
    """Tests for the regex fallback entity extraction (_extract_via_regex)."""

    def test_extract_title_case(self):
        """Finds title-cased words as topic entities."""
        text = "We use the Standard Architecture pattern for our Memory Tree."
        entities = _extract_via_regex(text)
        names = [e.name for e in entities]

        # "Standard Architecture" is a multi-word title-case match
        assert "Standard Architecture" in names or "Standard" in names
        # "Memory" should also be found
        assert any("Memory" in n for n in names)

        # All extracted entities should be type "topic" with confidence 0.4
        for e in entities:
            assert e.type == "topic"
            assert e.confidence == 0.4

    def test_extract_emphasised(self):
        """Finds **bold** and *italic* terms as concept entities."""
        text = "This is **critical** for the system and *important* to note."
        entities = _extract_via_regex(text)
        names = [e.name for e in entities]

        assert "critical" in names
        assert "important" in names

        # Emphasised terms are type "concept" with confidence 0.6
        for e in entities:
            if e.name in ("critical", "important"):
                assert e.type == "concept"
                assert e.confidence == 0.6

    def test_extract_marker_terms(self):
        """Finds terms after markers like 'project', 'module', 'skill'."""
        # Use lowercase names so they don't also match title-case regex first
        text = "The project alpha and module beta are integrated via skill gamma."
        entities = _extract_via_regex(text)
        names = [e.name for e in entities]

        assert "alpha" in names
        assert "beta" in names
        assert "gamma" in names

        # Marker terms are type "project" with confidence 0.5
        for e in entities:
            if e.name in ("alpha", "beta", "gamma"):
                assert e.type == "project"
                assert e.confidence == 0.5

    def test_extract_acronyms(self):
        """Finds ALL CAPS acronyms as project entities."""
        text = "The API uses JSON format with XML serialization and SSL encryption."
        entities = _extract_via_regex(text)
        names = [e.name for e in entities]

        assert "API" in names
        assert "JSON" in names
        assert "XML" in names
        assert "SSL" in names

        # Acronyms are type "project" with confidence 0.5
        for e in entities:
            if e.name in ("API", "JSON", "XML", "SSL"):
                assert e.type == "project"
                assert e.confidence == 0.5

    def test_extract_empty_text(self):
        """Returns empty list for empty input."""
        entities = _extract_via_regex("")
        assert entities == []

    def test_extract_short_text(self):
        """Returns empty list for very short text with no entities."""
        entities = _extract_via_regex("hi")
        assert entities == []

    def test_extract_capped_at_10(self):
        """Returns at most 10 entities."""
        # 15 title-case words (not at sentence start) — only 10 should be returned
        text = (
            "we discuss Alpha, Beta, Gamma, Delta, Epsilon, "
            "Zeta, Eta, Theta, Iota, Kappa, Lambda, Mu, "
            "Nu, Xi, Omicron as concepts."
        )
        entities = _extract_via_regex(text)
        assert len(entities) <= 10


# ===================================================================
# TestHandleExtractChunk — job handler integration
# ===================================================================

class TestHandleExtractChunk:
    """Tests for handle_extract_chunk with real DB and patched LLM."""

    def _setup_source_chunk_leaf(self, conn, chunk_id="chunk::001", content="Some meaningful content here."):
        """Insert a source, chunk, and leaf for testing."""
        _insert_source(conn)
        _insert_chunk(conn, chunk_id, content=content)
        _insert_leaf(conn, chunk_id)

    def test_no_chunk_id(self, db_conn):
        """Returns False when payload has no chunk_id."""
        job = _make_job({"source_id": "source::test"})
        result = handle_extract_chunk(job, db_conn)
        assert result is False

    def test_chunk_not_found(self, db_conn):
        """Returns False when chunk doesn't exist in DB."""
        # Insert source but no chunk
        _insert_source(db_conn)
        job = _make_job({"chunk_id": "chunk::nonexistent", "source_id": "source::test"})
        result = handle_extract_chunk(job, db_conn)
        assert result is False

    def test_empty_chunk_content(self, db_conn):
        """Returns True (not an error) for empty content — nothing to extract."""
        self._setup_source_chunk_leaf(db_conn, content="")
        job = _make_job({"chunk_id": "chunk::001", "source_id": "source::test"})
        result = handle_extract_chunk(job, db_conn)
        assert result is True

    def test_extract_and_record(self, db_conn):
        """Records entities and updates leaf state from pending_extraction to admitted."""
        # Setup with content that has regex-detectable entities
        content = "The project HermesAgent and system API integration are **critical**."
        self._setup_source_chunk_leaf(db_conn, content=content)

        job = _make_job({"chunk_id": "chunk::001", "source_id": "source::test"})

        # Patch call_llm to return None so it falls through to regex
        with patch("memory_tree.queue.extract_chunk.call_llm", return_value=None):
            result = handle_extract_chunk(job, db_conn)

        assert result is True

        # Verify entities were recorded in the DB via HotnessTracker
        tracker = HotnessTracker(db_conn)

        # "HermesAgent" should be found as marker term (project type)
        entity = tracker.get_entity("HermesAgent")
        assert entity is not None, "HermesAgent entity should have been recorded"
        assert entity.entity_type == "project"
        assert entity.mention_count >= 1

        # "API" should be found as acronym (project type, but also marker if preceded by marker word)
        # Actually "system API" — "system" is a marker word, so API might match via marker pattern
        # or it'll match as acronym. Either way, it should exist.
        entity_api = tracker.get_entity("API")
        assert entity_api is not None, "API entity should have been recorded"

        # "critical" should be found as emphasised term (concept type)
        entity_crit = tracker.get_entity("critical")
        assert entity_crit is not None, "critical entity should have been recorded"
        assert entity_crit.entity_type == "concept"

        # Verify leaf state was updated
        leaf_row = db_conn.execute(
            "SELECT state FROM leaves WHERE leaf_id = ?",
            ("leaf::chunk::001",),
        ).fetchone()
        assert leaf_row is not None
        assert leaf_row["state"] == "admitted"

    def test_extract_no_entities_returns_true(self, db_conn):
        """Returns True even when no entities are found (not an error).
        Note: leaf state stays pending_extraction since handler returns early
        before the leaf-update step when no entities are extracted."""
        self._setup_source_chunk_leaf(db_conn, content="simple lowercase text without any title case.")
        job = _make_job({"chunk_id": "chunk::001", "source_id": "source::test"})

        with patch("memory_tree.queue.extract_chunk.call_llm", return_value=None):
            result = handle_extract_chunk(job, db_conn)

        assert result is True

        # Leaf state stays pending_extraction — handler returns True early
        # when no entities found, before the leaf-update code runs
        leaf_row = db_conn.execute(
            "SELECT state FROM leaves WHERE leaf_id = ?",
            ("leaf::chunk::001",),
        ).fetchone()
        assert leaf_row["state"] == "pending_extraction"

    def test_extract_hot_entity_triggers_topic_build(self, db_conn):
        """When an entity becomes hot (level >= 2), handle_extract_chunk builds a topic tree."""
        # Setup multiple chunks that will make the same entity hot
        _insert_source(db_conn)

        # Insert chunks that all mention the same project with sufficient confidence
        chunk_ids = [f"chunk::hot_{i:03d}" for i in range(5)]
        for i, cid in enumerate(chunk_ids):
            _insert_chunk(db_conn, cid, content=f"The project HotEntity is a core component.", seq_index=i)
            _insert_leaf(db_conn, cid)

        # Process each chunk — after enough mentions, HotEntity should become hot
        for cid in chunk_ids:
            job = _make_job({"chunk_id": cid, "source_id": "source::test"})
            with patch("memory_tree.queue.extract_chunk.call_llm", return_value=None):
                result = handle_extract_chunk(job, db_conn)
            assert result is True

        # Verify entity was recorded and topic was built
        tracker = HotnessTracker(db_conn)
        entity = tracker.get_entity("HotEntity")
        assert entity is not None

        # HotEntity should have level >= 2 and is_topic_built = 1
        # (each mention: confidence 0.5 * weight 1.0 = 0.5, 5 mentions = 2.5 >= 2.0 HOTNESS_THRESHOLD)
        assert entity.level >= 2
        assert entity.is_topic_built == 1

        # Topic tree should exist in topic_trees table
        topic_row = db_conn.execute(
            "SELECT * FROM topic_trees WHERE tree_id = ?",
            ("topic::HotEntity",),
        ).fetchone()
        assert topic_row is not None
