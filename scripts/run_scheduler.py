#!/usr/bin/env python3
"""Scheduler daemon launcher for the Memory Tree pipeline.

Initializes the database, creates the scheduler with
Phase 4 cron tasks, and runs forever.

Usage:
    python scripts/run_scheduler.py

To stop: Ctrl+C (SIGINT)
"""

from __future__ import annotations

import logging
import signal
import sys
import time

from memory_tree.config import MEMORY_TREE_DB
from memory_tree.db import get_connection, init_db
from memory_tree.pipeline.digester import Digester
from memory_tree.queue.scheduler import Scheduler
from memory_tree.lifecycle.sealer import Sealer

logger = logging.getLogger(__name__)


def _setup_logging() -> None:
    """Configure basic logging for the scheduler daemon."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


_shutdown_requested = False


def _handle_signal(signum: int, frame: object) -> None:
    """Handle shutdown signals gracefully."""
    global _shutdown_requested
    _shutdown_requested = True
    logger.info("Shutdown signal received, stopping...")


def _seal_pending_global_nodes(conn):
    """Seal all unsealed global nodes from yesterday.

    Called by the scheduler daily at 00:00 UTC.
    """
    from datetime import datetime, timezone

    yesterday = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    nid = f"global::{yesterday}"

    row = conn.execute(
        "SELECT * FROM global_tree WHERE node_id = ? AND is_sealed = 0",
        (nid,),
    ).fetchone()

    if row:
        conn.execute(
            """UPDATE global_tree
               SET is_sealed = 1, sealed_at = datetime('now'),
                   summary = 'auto-sealed by scheduler'
               WHERE node_id = ?""",
            (nid,),
        )
        conn.commit()
        logger.info("Sealed pending global node: %s", nid)
    else:
        logger.info("No pending global nodes to seal for %s", yesterday)


def _generate_daily_digest(conn):
    """Generate the daily digest for yesterday.

    Called by the scheduler daily at 03:00 UTC.
    """
    from datetime import datetime, timezone

    yesterday = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sealer = Sealer(conn)
    digester = Digester(conn, sealer)

    result = digester.generate_digest(yesterday)
    if result:
        logger.info(
            "Daily digest generated for %s: %d entities, tone=%s",
            yesterday, result.entity_count, result.emotional_tone,
        )
    else:
        logger.warning("No daily digest generated for %s", yesterday)


def _run_flush_stale(conn):
    """Run stale-flush on all buffers.

    Called periodically by the scheduler.
    """
    from memory_tree.queue.flush_stale import (
        _seal_stale_buckets,
        _prune_old_chunks,
        _prune_cold_entities,
    )

    sealed = _seal_stale_buckets(conn)
    pruned_chunks = _prune_old_chunks(conn)
    pruned_entities = _prune_cold_entities(conn)

    if sealed or pruned_chunks or pruned_entities:
        logger.info(
            "Stale flush: %d buckets sealed, %d chunks pruned, %d entities pruned",
            sealed, pruned_chunks, pruned_entities,
        )


def _generate_weekly_digest(conn):
    """Generate the weekly digest.

    Called by the scheduler on Sundays at 04:00 UTC.
    """
    from datetime import datetime, timezone

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sealer = Sealer(conn)
    digester = Digester(conn, sealer)

    result = digester.generate_weekly_digest(today)
    if result:
        logger.info(
            "Weekly digest generated: %d entities, tone=%s",
            result.entity_count, result.emotional_tone,
        )
    else:
        logger.info("No weekly digest generated (no data yet)")


def _run_vacuum(conn):
    """Run VACUUM on the database.

    Called weekly by the scheduler.
    """
    try:
        conn.execute("VACUUM")
        logger.info("Database vacuum completed")
    except Exception as exc:
        logger.warning("Vacuum failed (non-fatal): %s", exc)


def main() -> None:
    """Main entry point — set up and run the scheduler daemon."""
    _setup_logging()
    logger.info("Memory Tree Scheduler starting...")

    # Initialize DB
    conn = get_connection()
    init_db(conn)
    logger.info("Database initialized: %s", MEMORY_TREE_DB)

    # Create scheduler
    scheduler = Scheduler(conn)

    # Register tasks
    # 1. Seal pending global nodes — daily at ~00:00 UTC
    scheduler.add_job(
        lambda: _seal_pending_global_nodes(conn),
        "interval",
        hours=24,
    )

    # 2. Generate daily digest — daily at ~03:00 UTC
    scheduler.add_job(
        lambda: _generate_daily_digest(conn),
        "interval",
        hours=24,
    )

    # 3. Stale flush — every hour
    scheduler.add_job(
        lambda: _run_flush_stale(conn),
        "interval",
        hours=1,
    )

    # 4. Weekly digest — every 24h (simple approach, runs daily but only
    #    actually generates on the day's first invocation)
    scheduler.add_job(
        lambda: _generate_weekly_digest(conn),
        "interval",
        hours=24,
    )

    # 5. Vacuum — every 7 days
    scheduler.add_job(
        lambda: _run_vacuum(conn),
        "interval",
        hours=168,
    )

    # Handle shutdown signals
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Start scheduler
    scheduler.start()
    logger.info("Scheduler running with 5 tasks. Press Ctrl+C to stop.")

    # Keep the main thread alive
    try:
        while not _shutdown_requested:
            time.sleep(1)
    except KeyboardInterrupt:
        pass

    # Graceful shutdown
    logger.info("Shutting down scheduler...")
    scheduler.stop()
    conn.close()
    logger.info("Scheduler stopped. Goodbye!")


if __name__ == "__main__":
    main()
