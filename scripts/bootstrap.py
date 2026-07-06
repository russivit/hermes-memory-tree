"""One-time setup: creates DB directories and initializes the memory tree database."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memory_tree.config import HERMES_HOME, MEMORY_TREE_DB
from memory_tree.db import get_connection, init_db


def bootstrap() -> None:
    db_dir = os.path.dirname(MEMORY_TREE_DB)
    os.makedirs(db_dir, exist_ok=True)
    conn = get_connection(MEMORY_TREE_DB)
    init_db(conn)
    conn.close()
    print(f"Memory Tree database initialized at: {MEMORY_TREE_DB}")
    print(f"Hermes home: {HERMES_HOME}")
    print(
        "Tables created: sources, chunks, chunks_fts, leaves, "
        "mem_tree_jobs, buckets, source_trees, entities, "
        "chunk_entities, topic_trees, global_tree, daily_digests, "
        "provenance, provenance_edges"
    )


if __name__ == "__main__":
    bootstrap()
