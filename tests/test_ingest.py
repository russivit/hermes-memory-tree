"""Tests for memory_tree.pipeline.ingest (full pipeline integration)."""

import os
import tempfile
from memory_tree.pipeline.ingest import ingest
from memory_tree.db import get_connection
from memory_tree.utils.hash import content_hash


class TestIngest:
    """Integration tests for the full ingest pipeline."""

    def _make_db(self):
        """Create a temporary SQLite database path."""
        f = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        f.close()
        return f.name

    def test_full_pipeline(self):
        db_path = self._make_db()
        try:
            content = (
                "Memory Tree Architecture\n\n"
                "This document describes the Memory Tree architecture. "
                "It is inspired by OpenHuman's hierarchical memory system.\n\n"
                "Key concepts include nodes, leaves, and traversal paths. " * 10
            )
            result = ingest(
                source_id='session::test123',
                source_type='session',
                content=content,
                metadata={'title': 'Test Session'},
                db_path=db_path
            )
            assert result.source_id == 'session::test123'
            assert result.chunk_count > 0
            assert result.job_count == result.chunk_count
            assert result.byte_size > 0

            # Verify in DB
            conn = get_connection(db_path)
            row = conn.execute(
                'SELECT COUNT(*) as cnt FROM chunks WHERE source_id = ?',
                ('session::test123',)
            ).fetchone()
            assert row['cnt'] == result.chunk_count

            row = conn.execute('SELECT COUNT(*) as cnt FROM mem_tree_jobs').fetchone()
            assert row['cnt'] == result.job_count

            row = conn.execute('SELECT COUNT(*) as cnt FROM leaves').fetchone()
            assert row['cnt'] == result.chunk_count
            conn.close()
        finally:
            os.unlink(db_path)

    def test_empty_content(self):
        db_path = self._make_db()
        try:
            result = ingest('session::empty', 'session', '', db_path=db_path)
            assert result.chunk_count == 0
            assert result.job_count == 0
        finally:
            os.unlink(db_path)

    def test_idempotent_reingest(self):
        db_path = self._make_db()
        try:
            content = 'Idempotent test content. ' * 30
            r1 = ingest('session::idem', 'session', content, db_path=db_path)
            r2 = ingest('session::idem', 'session', content, db_path=db_path)

            conn = get_connection(db_path)
            row = conn.execute(
                'SELECT COUNT(*) as cnt FROM chunks WHERE source_id = ?',
                ('session::idem',)
            ).fetchone()
            assert row['cnt'] == r1.chunk_count  # Not doubled
            assert r1.chunk_count == r2.chunk_count
            conn.close()
        finally:
            os.unlink(db_path)

    def test_dedup_skips_duplicate_content(self):
        """Exact duplicate content should be skipped (dedup_count > 0)."""
        db_path = self._make_db()
        try:
            content = 'Dedup test content. ' * 50
            r1 = ingest('session::dedup1', 'session', content, db_path=db_path)
            r2 = ingest('session::dedup2', 'session', content, db_path=db_path)

            assert r1.dedup_count == 0, 'First ingest should have no dedups'
            assert r1.chunk_count > 0, 'First ingest should have chunks'

            # Second ingest with same content should see dedups
            assert r2.dedup_count > 0, 'Duplicate content should be deduped'
            assert r2.chunk_count > 0, 'Result should still report total input chunks'

            # Verify only one set of chunks in DB (not doubled)
            conn = get_connection(db_path)
            row = conn.execute(
                'SELECT COUNT(*) as cnt FROM chunks'
            ).fetchone()
            assert row['cnt'] == r1.chunk_count, 'DB should not have doubled chunks'
            conn.close()
        finally:
            os.unlink(db_path)

    def test_dedup_does_not_skip_different_content(self):
        """Different content should NOT be deduped."""
        db_path = self._make_db()
        try:
            content_a = 'Content A. ' * 50
            content_b = 'Content B. ' * 50

            r1 = ingest('session::diff1', 'session', content_a, db_path=db_path)
            r2 = ingest('session::diff2', 'session', content_b, db_path=db_path)

            assert r1.dedup_count == 0
            assert r2.dedup_count == 0

            # Both sets of chunks should be in the DB
            conn = get_connection(db_path)
            total = conn.execute('SELECT COUNT(*) as cnt FROM chunks').fetchone()
            assert total['cnt'] == r1.chunk_count + r2.chunk_count
            conn.close()
        finally:
            os.unlink(db_path)

    def test_content_hash_format(self):
        """content_hash() should return a full SHA-256 hex digest."""
        h = content_hash('hello world')
        assert isinstance(h, str)
        assert len(h) == 64  # 256 bits = 64 hex chars
        assert h == 'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'
        # Verify it's deterministic
        assert content_hash('hello world') == h
        # Different input -> different hash
        assert content_hash('hello world!') != h

    def test_skip_dedup_disables_dedup(self):
        """skip_dedup=True should skip content-hash checks and tracking."""
        db_path = self._make_db()
        try:
            content = 'Skip dedup test content. ' * 30
            r1 = ingest(
                'session::skip1', 'session', content,
                db_path=db_path, skip_dedup=True,
            )
            # Second ingest with skip_dedup=True — different source, same content.
            # chunk_id dedup (INSERT OR IGNORE) still applies, but content_hashes
            # table is bypassed entirely.
            r2 = ingest(
                'session::skip2', 'session', content,
                db_path=db_path, skip_dedup=True,
            )

            assert r1.dedup_count == 0
            assert r2.dedup_count == 0

            # Verify content_hashes table is empty (no tracking happened)
            conn = get_connection(db_path)
            cnt = conn.execute(
                'SELECT COUNT(*) as cnt FROM content_hashes'
            ).fetchone()
            assert cnt['cnt'] == 0, (
                'With skip_dedup=True, content_hashes should be empty'
            )
            conn.close()
        finally:
            os.unlink(db_path)
