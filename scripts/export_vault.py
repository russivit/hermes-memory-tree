#!/usr/bin/env python3
"""Manual vault export: connects to DB and exports all Memory Tree data to Obsidian."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memory_tree.config import MEMORY_TREE_DB, OBSIDIAN_VAULT_PATH
from memory_tree.db import get_connection
from memory_tree.export.vault_exporter import VaultExporter


def main() -> None:
    """Run vault export and print statistics."""
    print(f"Connecting to database: {MEMORY_TREE_DB}")
    conn = get_connection(MEMORY_TREE_DB)
    try:
        exporter = VaultExporter(vault_path=OBSIDIAN_VAULT_PATH, conn=conn)
        print(f"Exporting to vault: {OBSIDIAN_VAULT_PATH}")
        summary = exporter.export_all()
        print(f"\nExport complete!")
        print(f"  Files created: {summary.files_created}")
        print(f"  Daily digests: {summary.daily_count}")
        print(f"  Topic trees:   {summary.topic_count}")
        print(f"  Source trees:  {summary.source_count}")
        print(f"  Vault path:    {summary.vault_path}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
