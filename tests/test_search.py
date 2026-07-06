"""Tests for memory_tree.retrieval.search — MemorySearch (Phase 5)."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.retrieval.search import MemorySearch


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


def _rebuild_fts(conn):
    """Rebuild the FTS5 index (required for external content tables)."""
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    conn.commit()


class TestMemorySearch:
    """Tests for the MemorySearch class — FTS5 full-text search."""

    def test_search_basic(self, db_conn):
        """Search for a keyword returns matching chunks."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="The quick brown fox jumps.",
                       seq_index=0)
        _insert_chunk(db_conn, "chunk::002", content="The lazy dog sleeps.",
                       seq_index=1)
        _rebuild_fts(db_conn)

        searcher = MemorySearch(db_conn)
        response = searcher.search("fox")

        assert response.total == 1
        assert len(response.results) == 1
        assert response.results[0].chunk_id == "chunk::001"
        assert "fox" in response.results[0].content

    def test_search_empty_query(self, db_conn):
        """Empty query returns empty results with total=0."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Some content.", seq_index=0)
        _rebuild_fts(db_conn)

        searcher = MemorySearch(db_conn)
        response = searcher.search("")

        assert response.total == 0
        assert response.results == []

    def test_search_by_source(self, db_conn):
        """Search filtered by source_id returns only matching chunks."""
        _insert_source(db_conn, "source::alpha")
        _insert_source(db_conn, "source::beta")
        _insert_chunk(db_conn, "chunk::001", source_id="source::alpha",
                      content="Alpha content here.", seq_index=0)
        _insert_chunk(db_conn, "chunk::002", source_id="source::beta",
                      content="Beta content here also alpha.", seq_index=0)
        _rebuild_fts(db_conn)

        searcher = MemorySearch(db_conn)

        # Search without filter should match both
        all_resp = searcher.search("alpha")
        assert all_resp.total == 2

        # Search with source filter should match only alpha
        alpha_resp = searcher.search("alpha", source_ids=["source::alpha"])
        assert alpha_resp.total == 1
        assert alpha_resp.results[0].source_id == "source::alpha"

    def test_search_by_entity(self, db_conn):
        """Search by entity name returns chunks linked to that entity."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Entity related content.",
                       seq_index=0)
        _insert_chunk(db_conn, "chunk::002", content="Another entity mention.",
                       seq_index=1)

        # Insert entity and chunk_entities links
        db_conn.execute(
            "INSERT INTO entities (entity_name, entity_type) VALUES (?, ?)",
            ("TestEntity", "topic"),
        )
        db_conn.execute(
            """INSERT INTO chunk_entities (chunk_id, entity_id)
               VALUES (?, (SELECT entity_id FROM entities WHERE entity_name = ?))""",
            ("chunk::001", "TestEntity"),
        )
        db_conn.commit()

        searcher = MemorySearch(db_conn)
        response = searcher.search_by_entity("TestEntity")

        assert len(response) == 1
        assert response[0]["chunk_id"] == "chunk::001"

    def test_search_by_date_range(self, db_conn):
        """Search by date range returns only chunks in that range."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::early", content="Early content.",
                       seq_index=0, created_at="2026-01-01 12:00:00")
        _insert_chunk(db_conn, "chunk::mid", content="Mid content.",
                       seq_index=1, created_at="2026-06-15 12:00:00")
        _insert_chunk(db_conn, "chunk::late", content="Late content.",
                       seq_index=2, created_at="2026-12-31 12:00:00")

        searcher = MemorySearch(db_conn)
        response = searcher.search_by_date_range("2026-06-01", "2026-12-31")

        assert len(response) == 2
        chunk_ids = {r["chunk_id"] for r in response}
        assert "chunk::mid" in chunk_ids
        assert "chunk::late" in chunk_ids
        assert "chunk::early" not in chunk_ids

    def test_search_limit(self, db_conn):
        """Search respects the limit parameter."""
        _insert_source(db_conn)
        for i in range(5):
            _insert_chunk(db_conn, f"chunk::{i:03d}",
                          content=f"Unique content number {i} for searching.",
                          seq_index=i)
        _rebuild_fts(db_conn)

        searcher = MemorySearch(db_conn)
        response = searcher.search("content", limit=3)

        assert len(response.results) == 3
        assert response.total == 3

    def test_search_no_results(self, db_conn):
        """Query with no matches returns empty results."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Python programming language.",
                       seq_index=0)
        _rebuild_fts(db_conn)

        searcher = MemorySearch(db_conn)
        response = searcher.search("zzzzzxyzyx")

        assert response.total == 0
        assert response.results == []
