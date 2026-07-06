"""Tests for memory_tree.retrieval.context — ContextBuilder (Phase 5)."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.retrieval.context import ContextBuilder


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


class TestContextBuilder:
    """Tests for the ContextBuilder class — context assembly."""

    def test_build_context_basic(self, db_conn):
        """Search and build context from matching chunks."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001",
                      content="The quick brown fox jumps over the lazy dog.",
                      seq_index=0)
        _insert_chunk(db_conn, "chunk::002",
                      content="Python is a great programming language.",
                      seq_index=1)
        _rebuild_fts(db_conn)

        builder = ContextBuilder(db_conn)
        context = builder.build_context("fox")

        assert context.context != ""
        assert "fox" in context.context
        assert context.token_count > 0
        # sources should contain chunk_ids
        assert "chunk::001" in context.sources

    def test_build_context_empty_query(self, db_conn):
        """Empty query returns empty context."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Some content.", seq_index=0)

        builder = ContextBuilder(db_conn)
        context = builder.build_context("")

        assert context.context == ""
        assert context.token_count == 0
        assert context.sources == []

    def test_build_context_max_tokens(self, db_conn):
        """Build context with small max_tokens verifies truncation."""
        _insert_source(db_conn)
        # Insert chunks with substantial and searchable content
        _insert_chunk(db_conn, "chunk::big1",
                      content="aardvark " + "A" * 380, seq_index=0)
        _insert_chunk(db_conn, "chunk::big2",
                      content="beetle " + "B" * 380, seq_index=1)
        _rebuild_fts(db_conn)

        builder = ContextBuilder(db_conn)
        # Very small max_tokens should force truncation
        context = builder.build_context("aardvark", max_tokens=10)

        # With max_tokens=10 and ~400-char content (~100 tokens),
        # only a fraction should make it
        assert context.token_count <= 10

    def test_build_context_max_tokens_partial(self, db_conn):
        """Larger max_tokens captures more content."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::big1",
                      content="xylophone " + "X" * 180, seq_index=0)
        _insert_chunk(db_conn, "chunk::big2",
                      content="yacht " + "Y" * 180, seq_index=1)
        _rebuild_fts(db_conn)

        builder = ContextBuilder(db_conn)
        # ~200 chars ≈ 50 tokens per chunk, 2 chunks ≈ 100 tokens
        # max_tokens=60 should fit first chunk fully and part of second
        context = builder.build_context("xylophone", max_tokens=60)

        assert context.token_count <= 60
        assert len(context.sources) >= 1

    def test_build_daily_context_none(self, db_conn):
        """Date with no digest returns None."""
        builder = ContextBuilder(db_conn)
        result = builder.build_daily_context("2099-12-31")
        assert result is None

    def test_build_topic_context_none(self, db_conn):
        """Entity with no topic tree returns None."""
        builder = ContextBuilder(db_conn)
        result = builder.build_topic_context("NoSuchEntity")
        assert result is None

    def test_build_context_sources_field(self, db_conn):
        """ContextResult.sources contains chunk_ids of included chunks."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::src1",
                      content="Matching content about cats and kittens.",
                      seq_index=0)
        _insert_chunk(db_conn, "chunk::src2",
                      content="Matching content about dogs and puppies.",
                      seq_index=1)
        _rebuild_fts(db_conn)

        builder = ContextBuilder(db_conn)
        context = builder.build_context("matching")

        assert len(context.sources) >= 2
        assert "chunk::src1" in context.sources
        assert "chunk::src2" in context.sources
