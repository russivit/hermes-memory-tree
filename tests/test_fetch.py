"""Tests for memory_tree.retrieval.fetch — ChunkFetcher (Phase 5)."""

import sqlite3

import pytest

from memory_tree.db import init_db
from memory_tree.retrieval.fetch import ChunkFetcher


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


def _insert_leaf(conn, chunk_id, bucket_id=None, state="admitted"):
    leaf_id = f"leaf::{chunk_id}"
    conn.execute(
        """INSERT OR IGNORE INTO leaves
           (leaf_id, chunk_id, state, bucket_id, created_at, updated_at)
           VALUES (?, ?, ?, ?, datetime('now'), datetime('now'))""",
        (leaf_id, chunk_id, state, bucket_id),
    )
    conn.commit()


class TestChunkFetcher:
    """Tests for the ChunkFetcher class — chunk retrieval."""

    def test_fetch_exists(self, db_conn):
        """Fetch an existing chunk by ID."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="Fetchable content.", seq_index=0)

        fetcher = ChunkFetcher(db_conn)
        chunk = fetcher.fetch("chunk::001")

        assert chunk is not None
        assert chunk.chunk_id == "chunk::001"
        assert chunk.content == "Fetchable content."

    def test_fetch_missing(self, db_conn):
        """Fetch a non-existent chunk returns None."""
        fetcher = ChunkFetcher(db_conn)
        chunk = fetcher.fetch("chunk::nonexistent")
        assert chunk is None

    def test_fetch_many(self, db_conn):
        """Fetch multiple chunks by ID list."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="First chunk.", seq_index=0)
        _insert_chunk(db_conn, "chunk::002", content="Second chunk.", seq_index=1)
        _insert_chunk(db_conn, "chunk::003", content="Third chunk.", seq_index=2)

        fetcher = ChunkFetcher(db_conn)
        chunks = fetcher.fetch_many(["chunk::001", "chunk::002", "chunk::003"])

        assert len(chunks) == 3
        assert chunks[0].chunk_id == "chunk::001"
        assert chunks[1].chunk_id == "chunk::002"
        assert chunks[2].chunk_id == "chunk::003"

    def test_fetch_many_partial(self, db_conn):
        """Fetch with some non-existent IDs returns only existing chunks."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::001", content="First chunk.", seq_index=0)
        _insert_chunk(db_conn, "chunk::003", content="Third chunk.", seq_index=1)

        fetcher = ChunkFetcher(db_conn)
        chunks = fetcher.fetch_many(["chunk::001", "chunk::002", "chunk::003"])

        assert len(chunks) == 2
        ids = [c.chunk_id for c in chunks]
        assert "chunk::001" in ids
        assert "chunk::003" in ids

    def test_fetch_by_source(self, db_conn):
        """Fetch all chunks for a source."""
        _insert_source(db_conn, "source::alpha")
        _insert_source(db_conn, "source::beta")
        _insert_chunk(db_conn, "chunk::a1", source_id="source::alpha",
                      content="Alpha one.", seq_index=0)
        _insert_chunk(db_conn, "chunk::a2", source_id="source::alpha",
                      content="Alpha two.", seq_index=1)
        _insert_chunk(db_conn, "chunk::b1", source_id="source::beta",
                      content="Beta one.", seq_index=0)

        fetcher = ChunkFetcher(db_conn)
        chunks = fetcher.fetch_by_source("source::alpha")

        assert len(chunks) == 2
        assert chunks[0].chunk_id == "chunk::a1"
        assert chunks[1].chunk_id == "chunk::a2"

    def test_fetch_by_source_empty(self, db_conn):
        """Non-existent source returns empty list."""
        fetcher = ChunkFetcher(db_conn)
        chunks = fetcher.fetch_by_source("source::nonexistent")
        assert chunks == []

    def test_fetch_by_bucket(self, db_conn):
        """Fetch chunks by bucket via leaf links."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::bucket1", content="In bucket.", seq_index=0)
        _insert_chunk(db_conn, "chunk::no_bucket", content="Not in bucket.", seq_index=1)

        # Create bucket
        db_conn.execute(
            """INSERT INTO buckets (bucket_id, tree_kind, tree_key, level, seq, is_sealed, created_at)
               VALUES ('bucket::l0_0', 'source', 'source::test', 0, 0, 1, datetime('now'))"""
        )
        # Link chunk::bucket1 to the bucket via a leaf
        _insert_leaf(db_conn, "chunk::bucket1", bucket_id="bucket::l0_0", state="sealed")
        db_conn.commit()

        fetcher = ChunkFetcher(db_conn)
        chunks = fetcher.fetch_by_bucket("bucket::l0_0")

        assert len(chunks) == 1
        assert chunks[0].chunk_id == "chunk::bucket1"
