"""Tests for memory_tree.export.vault_exporter — VaultExporter (Phase 5)."""

import os
import shutil
import sqlite3
import tempfile

import pytest

from memory_tree.db import init_db
from memory_tree.export.vault_exporter import VaultExporter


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


class TestVaultExporter:
    """Tests for the VaultExporter class — Obsidian vault export."""

    def test_export_daily_none(self, db_conn):
        """Non-existent date returns None."""
        vault_path = tempfile.mkdtemp()
        try:
            exporter = VaultExporter(db_conn, vault_path=vault_path)
            result = exporter.export_daily("2099-12-31")
            assert result is None
        finally:
            shutil.rmtree(vault_path, ignore_errors=True)

    def test_export_topic_none(self, db_conn):
        """Non-existent entity returns None."""
        vault_path = tempfile.mkdtemp()
        try:
            exporter = VaultExporter(db_conn, vault_path=vault_path)
            result = exporter.export_topic("NoSuchEntity")
            assert result is None
        finally:
            shutil.rmtree(vault_path, ignore_errors=True)

    def test_export_source_none(self, db_conn):
        """Non-existent source returns None."""
        vault_path = tempfile.mkdtemp()
        try:
            exporter = VaultExporter(db_conn, vault_path=vault_path)
            result = exporter.export_source("source::nonexistent")
            assert result is None
        finally:
            shutil.rmtree(vault_path, ignore_errors=True)

    def test_export_index_empty(self, db_conn):
        """Export INDEX with no data creates file with correct content."""
        vault_path = tempfile.mkdtemp()
        try:
            exporter = VaultExporter(db_conn, vault_path=vault_path)
            result = exporter.export_index()
            assert result is not None
            assert os.path.exists(result)

            with open(result, "r") as f:
                content = f.read()

            assert "Hermes Memory Tree Index" in content
            assert "## Daily" in content
            assert "## Topics" in content
            assert "## Sources" in content
        finally:
            shutil.rmtree(vault_path, ignore_errors=True)

    def test_export_all_empty(self, db_conn):
        """export_all with no data returns summary with all counts 0."""
        vault_path = tempfile.mkdtemp()
        try:
            exporter = VaultExporter(db_conn, vault_path=vault_path)
            summary = exporter.export_all()

            assert summary.files_created == 1  # just INDEX.md
            assert summary.daily_count == 0
            assert summary.topic_count == 0
            assert summary.source_count == 0
            assert summary.vault_path == vault_path
        finally:
            shutil.rmtree(vault_path, ignore_errors=True)

    def test_export_daily_creates_file(self, db_conn):
        """Insert daily digest, export_daily writes .md file, file exists."""
        _insert_source(db_conn)
        _insert_chunk(db_conn, "chunk::digest", content="Daily digest content.",
                       seq_index=0)

        # Insert a daily digest row
        db_conn.execute(
            """INSERT INTO daily_digests (date, summary, node_count, generated_at)
               VALUES ('2026-07-04', 'Summary of July 4th.', 5, datetime('now'))"""
        )
        db_conn.commit()

        vault_path = tempfile.mkdtemp()
        try:
            exporter = VaultExporter(db_conn, vault_path=vault_path)
            result = exporter.export_daily("2026-07-04")

            assert result is not None
            assert os.path.exists(result)
            assert os.path.basename(result) == "2026-07-04.md"
            assert "daily" in result.lower()

            with open(result, "r") as f:
                content = f.read()
            assert "# 2026-07-04" in content
            assert "2026-07-04" in content
            assert "Summary of July 4th." in content
        finally:
            shutil.rmtree(vault_path, ignore_errors=True)

    def test_vault_path_created(self, db_conn):
        """VaultExporter creates vault directory."""
        vault_path = tempfile.mkdtemp()
        try:
            nested = os.path.join(vault_path, "subdir", "vault")
            exporter = VaultExporter(db_conn, vault_path=nested)
            # export_index should create the directory
            result = exporter.export_index()
            assert result is not None
            assert os.path.exists(nested)
        finally:
            shutil.rmtree(vault_path, ignore_errors=True)
