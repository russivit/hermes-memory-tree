"""Stale flush job handler — flushes stale buffers and prunes old data.

Handles:
1. Sealing stale buckets (source, topic, global) past BUFFER_MAX_AGE.
2. Deleting chunks older than CHUNK_RETENTION_DAYS.
3. Removing entities with hotness below HOTNESS_PRUNE_THRESHOLD.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone

from memory_tree.config import (
    BUFFER_MAX_AGE_SECONDS,
    CHUNK_RETENTION_DAYS,
    HOTNESS_PRUNE_THRESHOLD,
)
from memory_tree.queue.job import Job

logger = logging.getLogger(__name__)


def handle_flush_stale(job: Job, conn: sqlite3.Connection) -> bool:
    """Handle a flush_stale job.

    Workflow:
    1. Find all buckets where is_sealed=0 and created_at is past BUFFER_MAX_AGE.
    2. Seal each stale bucket.
    3. Prune old chunks (> CHUNK_RETENTION_DAYS).
    4. Prune cold entities (hotness < HOTNESS_PRUNE_THRESHOLD).

    Args:
        job: The flush_stale job instance.
        conn: Database connection.

    Returns:
        True if flush completed (even if nothing was flushed).
    """
    job_id = job.job_id
    logger.info("Flush stale job %d: starting", job_id)

    try:
        sealed_count = _seal_stale_buckets(conn)
        pruned_chunks = _prune_old_chunks(conn)
        pruned_entities = _prune_cold_entities(conn)

        logger.info(
            "Flush stale job %d: sealed %d stale buckets, "
            "pruned %d chunks, %d entities",
            job_id, sealed_count, pruned_chunks, pruned_entities,
        )
        return True

    except Exception as exc:
        logger.error("Flush stale job %d failed: %s", job_id, exc)
        return False


def _seal_stale_buckets(conn: sqlite3.Connection) -> int:
    """Seal all unsealed buckets past BUFFER_MAX_AGE_SECONDS."""
    rows = conn.execute(
        """SELECT bucket_id FROM buckets
           WHERE is_sealed = 0
           AND created_at < datetime('now', ?)""",
        (f"-{BUFFER_MAX_AGE_SECONDS} seconds",),
    ).fetchall()

    count = 0
    for row in rows:
        conn.execute(
            """UPDATE buckets SET is_sealed = 1,
               sealed_at = datetime('now')
               WHERE bucket_id = ?""",
            (row["bucket_id"],),
        )
        count += 1

    if count:
        conn.commit()

    return count


def _prune_old_chunks(conn: sqlite3.Connection) -> int:
    """Delete chunks older than CHUNK_RETENTION_DAYS."""
    old_chunks = conn.execute(
        "SELECT chunk_id FROM chunks WHERE created_at < datetime('now', ?)",
        (f"-{CHUNK_RETENTION_DAYS} days",),
    ).fetchall()

    if not old_chunks:
        return 0

    chunk_ids = [r["chunk_id"] for r in old_chunks]
    placeholders = ",".join("?" for _ in chunk_ids)

    # Delete from FTS first
    try:
        conn.execute(
            f"""DELETE FROM chunks_fts WHERE rowid IN
               (SELECT rowid FROM chunks WHERE chunk_id IN ({placeholders}))""",
            chunk_ids,
        )
    except sqlite3.OperationalError:
        pass

    # Cascade deletes
    conn.execute(
        f"DELETE FROM chunk_entities WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    )
    conn.execute(
        f"DELETE FROM leaves WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    )
    conn.execute(
        f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    )

    conn.commit()
    return len(chunk_ids)


def _prune_cold_entities(conn: sqlite3.Connection) -> int:
    """Delete entities with hotness below HOTNESS_PRUNE_THRESHOLD."""
    cold = conn.execute(
        """SELECT entity_id FROM entities
           WHERE hotness_score < ?""",
        (HOTNESS_PRUNE_THRESHOLD,),
    ).fetchall()

    if not cold:
        return 0

    ids = [r["entity_id"] for r in cold]
    placeholders = ",".join("?" for _ in ids)

    conn.execute(
        f"DELETE FROM chunk_entities WHERE entity_id IN ({placeholders})",
        ids,
    )
    # Delete orphaned topic_trees
    conn.execute(
        f"""DELETE FROM topic_trees WHERE root_bucket IS NULL
           AND entity_name IN (
               SELECT entity_name FROM entities
               WHERE entity_id IN ({placeholders})
           )""",
        ids,
    )
    conn.execute(
        f"DELETE FROM entities WHERE entity_id IN ({placeholders})",
        ids,
    )

    conn.commit()
    return len(ids)
