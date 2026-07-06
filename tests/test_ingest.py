"""Tests for memory_tree.pipeline.ingest (full pipeline integration)."""

import os
import tempfile
from memory_tree.pipeline.ingest import ingest
from memory_tree.db import get_connection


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
