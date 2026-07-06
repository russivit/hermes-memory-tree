"""Seal job handler — processes seal_l0 and seal_l1 jobs.

Loads bucket content, generates a summary via the Sealer, and
updates the bucket record.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any

from memory_tree.lifecycle.bucket import Bucket
from memory_tree.lifecycle.sealer import Sealer
from memory_tree.queue.job import Job

logger = logging.getLogger(__name__)


def handle_seal_job(job: Job, conn: sqlite3.Connection, sealer: Sealer) -> bool:
    """Handle a seal job (seal_l0, seal_l1).

    Workflow:
    1. Load the bucket from the job payload.
    2. Load all leaf texts from the bucket (or child bucket summaries).
    3. Generate a summary via the Sealer.
    4. Record the summary on the bucket and mark it sealed.

    Args:
        job: The seal job instance.
        conn: Database connection.
        sealer: Sealer instance for LLM summarization.

    Returns:
        True if summarization succeeded.
    """
    payload = job.payload_dict
    bucket_id = payload.get("bucket_id")
    if not bucket_id:
        logger.error("Seal job %d has no bucket_id in payload", job.job_id)
        return False

    bucket = Bucket.load(bucket_id, conn)
    if bucket is None:
        logger.error("Seal job %d: bucket %s not found", job.job_id, bucket_id)
        return False

    # Collect texts to summarise
    texts = _collect_bucket_texts(bucket, conn)

    if not texts:
        logger.warning("Seal job %d: bucket %s has no content", job.job_id, bucket_id)
        # Still mark it sealed with empty summary
        bucket.seal("", conn)
        return True

    # Generate summary
    result = sealer.summarize(texts)
    bucket.seal(result.summary, conn, summary_tokens=result.token_count)
    logger.info(
        "Seal job %d: sealed bucket %s (%s, %d tokens, method=%s)",
        job.job_id,
        bucket_id,
        result.method,
        result.token_count,
        result.method,
    )
    return True


def _collect_bucket_texts(bucket: Bucket, conn: sqlite3.Connection) -> list[str]:
    """Collect all text content from a bucket.

    For L0 buckets, reads the chunk content from each leaf.
    For L1/L2 buckets, reads summary_text from child buckets.

    Args:
        bucket: The bucket to collect texts from.
        conn: Database connection.

    Returns:
        List of text strings to summarise.
    """
    if bucket.level == 0:
        # L0: read chunk content from leaves in this bucket
        rows = conn.execute(
            """SELECT c.content FROM leaves l
               JOIN chunks c ON l.chunk_id = c.chunk_id
               WHERE l.bucket_id = ?
               ORDER BY l.bucket_seq ASC, l.leaf_id ASC""",
            (bucket.bucket_id,),
        ).fetchall()
        return [row["content"] for row in rows if row["content"]]
    else:
        # L1/L2: read summary_text from child buckets
        rows = conn.execute(
            """SELECT summary_text FROM buckets
               WHERE parent_bucket = ?
               ORDER BY seq ASC""",
            (bucket.bucket_id,),
        ).fetchall()
        return [row["summary_text"] for row in rows if row["summary_text"]]
