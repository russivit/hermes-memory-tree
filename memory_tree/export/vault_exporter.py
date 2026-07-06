"""Obsidian vault exporter — export Memory Tree to Markdown files."""

from __future__ import annotations

import os
import sqlite3
from typing import NamedTuple

from memory_tree.config import OBSIDIAN_VAULT_PATH
from memory_tree.export.templates import (
    DAILY_TEMPLATE,
    TOPIC_TEMPLATE,
    SOURCE_TEMPLATE,
    INDEX_TEMPLATE,
)
from memory_tree.utils.time_utils import now_utc


class ExportSummary(NamedTuple):
    """Summary of a vault export operation."""
    files_created: int
    daily_count: int
    topic_count: int
    source_count: int
    vault_path: str


class VaultExporter:
    """Export Memory Tree contents to an Obsidian vault as Markdown files.

    Uses [[wikilinks]] for cross-references. Creates organized directory
    structure: Daily/, Topics/, Sources/, and an INDEX.md.

    Attributes:
        _conn: Database connection.
        vault_path: Path to the Obsidian vault directory.
    """

    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        vault_path: str | None = None,
    ) -> None:
        """Initialize the vault exporter.

        Args:
            conn: Database connection. Required for export operations.
            vault_path: Path to Obsidian vault. Defaults to OBSIDIAN_VAULT_PATH
                from config if None.
        """
        self.vault_path = vault_path or OBSIDIAN_VAULT_PATH
        self._conn = conn

    def _ensure_dirs(self) -> None:
        """Create vault subdirectories if they don't exist."""
        for sub in ["Daily", "Topics", "Sources"]:
            os.makedirs(os.path.join(self.vault_path, sub), exist_ok=True)

    def export_all(self) -> ExportSummary:
        """Export all Memory Tree data to the vault.

        Exports daily digests, topic trees, source trees, and generates
        an INDEX.md.

        Returns:
            ExportSummary with file counts.
        """
        if self._conn is None:
            raise RuntimeError("Database connection required for export")

        self._ensure_dirs()

        daily_count = 0
        topic_count = 0
        source_count = 0

        # Export daily digests
        digests = self._conn.execute(
            """SELECT date, summary, top_entities FROM daily_digests
               ORDER BY date DESC LIMIT 365"""
        ).fetchall()
        for row in digests:
            path = self.export_daily(row["date"])
            if path:
                daily_count += 1

        # Export topic trees
        topics = self._conn.execute(
            """SELECT tt.entity_name FROM topic_trees tt
               JOIN entities e ON e.entity_name = tt.entity_name
               ORDER BY e.hotness_score DESC"""
        ).fetchall()
        for row in topics:
            path = self.export_topic(row["entity_name"])
            if path:
                topic_count += 1

        # Export source trees
        sources = self._conn.execute(
            """SELECT source_id FROM source_trees ORDER BY source_id"""
        ).fetchall()
        for row in sources:
            path = self.export_source(row["source_id"])
            if path:
                source_count += 1

        # Export index
        self.export_index()

        total = daily_count + topic_count + source_count + 1  # +1 for INDEX.md

        return ExportSummary(
            files_created=total,
            daily_count=daily_count,
            topic_count=topic_count,
            source_count=source_count,
            vault_path=self.vault_path,
        )

    def export_daily(self, date: str) -> str | None:
        """Export a daily digest to Daily/{date}.md.

        Args:
            date: Date string (YYYY-MM-DD).

        Returns:
            Path to created file, or None if no data for this date.
        """
        if self._conn is None:
            raise RuntimeError("Database connection required for export")

        row = self._conn.execute(
            """SELECT * FROM daily_digests WHERE date = ?""",
            (date,),
        ).fetchone()
        if row is None:
            # Try global_tree
            row = self._conn.execute(
                """SELECT * FROM global_tree WHERE date = ?""",
                (date,),
            ).fetchone()
            if row is None:
                return None

        summary = row["summary"] if "summary" in row.keys() else (row["digest_text"] if "digest_text" in row.keys() else "")
        entities_raw = row["top_entities"] if "top_entities" in row.keys() else "[]"

        # Format entities
        import json
        try:
            entities = json.loads(entities_raw)
        except (json.JSONDecodeError, TypeError):
            entities = []

        entity_lines = "\n".join(
            f"- [[{e.get('name', e)}]]"
            for e in (entities if isinstance(entities, list) else [])
        ) or "- _None_"

        # Format chunks
        chunks = self._conn.execute(
            """SELECT c.chunk_id, c.content
               FROM chunks c
               JOIN global_tree g ON g.date = ?
               ORDER BY c.seq_index ASC
               LIMIT 50""",
            (date,),
        ).fetchall()

        chunk_lines = "\n".join(
            f"- [[{r['chunk_id']}]] — {r['content'][:80]}..."
            for r in chunks
        ) or "- _No chunks_"

        content = DAILY_TEMPLATE.format(
            date=date,
            summary=summary or "_No summary available_",
            entities=entity_lines,
            chunks=chunk_lines,
        )

        file_path = os.path.join(self.vault_path, "Daily", f"{date}.md")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        return file_path

    def export_topic(self, entity_name: str) -> str | None:
        """Export a topic tree to Topics/{entity_name}.md.

        Args:
            entity_name: Entity name.

        Returns:
            Path to created file, or None if no topic tree.
        """
        if self._conn is None:
            raise RuntimeError("Database connection required for export")

        row = self._conn.execute(
            """SELECT e.*, tt.root_bucket, tt.leaf_count, tt.depth
               FROM topic_trees tt
               JOIN entities e ON e.entity_name = tt.entity_name
               WHERE tt.entity_name = ?""",
            (entity_name,),
        ).fetchone()
        if row is None:
            return None

        # Get bucket summary
        summary = ""
        if row["root_bucket"]:
            bucket = self._conn.execute(
                "SELECT summary_text FROM buckets WHERE bucket_id = ?",
                (row["root_bucket"],),
            ).fetchone()
            if bucket:
                summary = bucket["summary_text"] or ""

        # Get entity chunks
        chunks = self._conn.execute(
            """SELECT c.chunk_id, c.content
               FROM chunks c
               JOIN chunk_entities ce ON c.chunk_id = ce.chunk_id
               JOIN entities e ON e.entity_id = ce.entity_id
               WHERE e.entity_name = ?
               ORDER BY ce.confidence DESC
               LIMIT 50""",
            (entity_name,),
        ).fetchall()

        chunk_lines = "\n".join(
            f"- [[{r['chunk_id']}]] — {r['content'][:80]}..."
            for r in chunks
        ) or "- _No chunks_"

        content = TOPIC_TEMPLATE.format(
            entity_name=entity_name,
            entity_type=row["entity_type"],
            hotness=float(row["hotness_score"]),
            mention_count=row["mention_count"],
            tree_exists="yes" if row["root_bucket"] else "no",
            summary=summary or "_No summary_",
            chunks=chunk_lines,
        )

        safe_name = entity_name.replace("/", "_").replace("\\", "_").replace(":", "_")
        file_path = os.path.join(self.vault_path, "Topics", f"{safe_name}.md")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        return file_path

    def export_source(self, source_id: str) -> str | None:
        """Export a source tree to Sources/{safe_source_id}.md.

        Args:
            source_id: Source identifier.

        Returns:
            Path to created file, or None if no source.
        """
        if self._conn is None:
            raise RuntimeError("Database connection required for export")

        source = self._conn.execute(
            """SELECT * FROM sources WHERE source_id = ?""",
            (source_id,),
        ).fetchone()
        if source is None:
            return None

        # Count chunks and tokens
        chunk_stats = self._conn.execute(
            """SELECT COUNT(*) as cnt, COALESCE(SUM(token_count), 0) as tokens
               FROM chunks WHERE source_id = ?""",
            (source_id,),
        ).fetchone()

        # Get tree structure
        tree = self._conn.execute(
            """SELECT bucket_id, level, summary_text, leaf_count, is_sealed
               FROM buckets
               WHERE tree_kind = 'source' AND tree_key = ?
               ORDER BY level DESC, seq ASC""",
            (source_id,),
        ).fetchall()

        tree_lines = "\n".join(
            f"- **L{r['level']}:** {r['bucket_id']} "
            f"(leaves: {r['leaf_count']}, sealed: {bool(r['is_sealed'])})"
            + (f" — {r['summary_text'][:60]}..." if r['summary_text'] else "")
            for r in tree
        ) or "- _No tree structure_"

        # Get leaves
        leaves = self._conn.execute(
            """SELECT l.leaf_id, l.chunk_id, l.state, l.bucket_seq,
                      c.content
               FROM leaves l
               JOIN chunks c ON c.chunk_id = l.chunk_id
               WHERE c.source_id = ?
               ORDER BY l.bucket_seq ASC NULLS LAST
               LIMIT 50""",
            (source_id,),
        ).fetchall()

        leaf_lines = "\n".join(
            f"- [[{r['chunk_id']}]] (seq: {r['bucket_seq']}, "
            f"state: {r['state']}) — {r['content'][:60]}..."
            for r in leaves
        ) or "- _No leaves_"

        content = SOURCE_TEMPLATE.format(
            source_id=source_id,
            source_type=source["source_type"],
            chunk_count=chunk_stats["cnt"],
            token_count=chunk_stats["tokens"],
            tree_structure=tree_lines,
            leaves=leaf_lines,
        )

        safe_id = source_id.replace("/", "_").replace("\\", "_").replace(":", "_")
        file_path = os.path.join(self.vault_path, "Sources", f"{safe_id}.md")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        return file_path

    def export_index(self) -> str:
        """Export INDEX.md with navigation links to all exported files.

        Returns:
            Path to created INDEX.md.
        """
        if self._conn is None:
            raise RuntimeError("Database connection required for export")

        # Daily index
        digests = self._conn.execute(
            """SELECT date FROM daily_digests
               ORDER BY date DESC LIMIT 365"""
        ).fetchall()
        daily_index = "\n".join(
            f"- [[Daily/{r['date']}|{r['date']}]]" for r in digests
        ) or "- _No daily digests_"

        # Topic index
        topics = self._conn.execute(
            """SELECT tt.entity_name FROM topic_trees tt
               JOIN entities e ON e.entity_name = tt.entity_name
               ORDER BY e.hotness_score DESC"""
        ).fetchall()
        topic_index = "\n".join(
            f"- [[Topics/{r['entity_name']}|{r['entity_name']}]]"
            for r in topics
        ) or "- _No topic trees_"

        # Source index
        sources = self._conn.execute(
            """SELECT source_id FROM source_trees ORDER BY source_id"""
        ).fetchall()
        source_index = "\n".join(
            f"- [[Sources/{r['source_id']}|{r['source_id']}]]"
            for r in sources
        ) or "- _No source trees_"

        content = INDEX_TEMPLATE.format(
            generated_at=now_utc(),
            daily_index=daily_index,
            topic_index=topic_index,
            source_index=source_index,
        )

        file_path = os.path.join(self.vault_path, "INDEX.md")
        os.makedirs(self.vault_path, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)

        return file_path
