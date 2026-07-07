"""Job handler for the Curator Agent — runs periodic curation cycles.

Follows the pattern of existing job handlers (digest_daily.py, flush_stale.py).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from memory_tree.config import MEMORY_TREE_DB
from memory_tree.db import get_connection, init_db
from memory_tree.utils.time_utils import now_utc_iso

logger = logging.getLogger(__name__)


def handle_curator_job(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a full curator cycle.

    Args:
        payload: Optional dict with keys:
            - consolidate (bool): Whether to consolidate duplicates (default: True)
            - db_path (str): Override DB path.

    Returns:
        Dict with curation stats from run_curation_cycle().
    """
    payload = payload or {}
    db_path = payload.get("db_path") or MEMORY_TREE_DB
    consolidate = bool(payload.get("consolidate", True))

    conn = get_connection(db_path)
    try:
        init_db(conn)

        from memory_tree.curator.curator import CuratorAgent

        agent = CuratorAgent(conn)
        stats = agent.run_curation_cycle(consolidate=consolidate)

        logger.info("Curator job completed at %s: %s", now_utc_iso(), json.dumps(stats))
        return stats
    except Exception:
        logger.exception("Curator job failed")
        raise
    finally:
        conn.close()
