"""Digest daily job handler — processes digest_daily jobs.

Calls the Digester to generate a daily digest for a given date
and seals the global node.
"""

from __future__ import annotations

import logging
import sqlite3

from memory_tree.pipeline.digester import Digester
from memory_tree.queue.job import Job

logger = logging.getLogger(__name__)


def handle_digest_daily(job: Job, conn: sqlite3.Connection,
                        digester: Digester) -> bool:
    """Handle a digest_daily job.

    Workflow:
    1. Get the target date from the job payload.
    2. Call digester.generate_digest(date).
    3. If successful, the global node gets sealed automatically.
    4. Log the result.

    Args:
        job: The digest_daily job instance.
        conn: Database connection.
        digester: Digester instance.

    Returns:
        True if the digest was generated successfully.
    """
    payload = job.payload_dict
    date = payload.get("date")
    if not date:
        logger.error("Digest daily job %d has no date in payload", job.job_id)
        return False

    try:
        result = digester.generate_digest(date)
        if result is None:
            logger.warning(
                "Digest daily job %d: no data for date %s",
                job.job_id, date,
            )
            return False

        logger.info(
            "Digest daily job %d: generated digest for %s "
            "(%d entities, %d nodes)",
            job.job_id, date, result.entity_count,
            len(result.top_entities),
        )
        return True

    except Exception as exc:
        logger.error(
            "Digest daily job %d failed for date %s: %s",
            job.job_id, date, exc,
        )
        return False
