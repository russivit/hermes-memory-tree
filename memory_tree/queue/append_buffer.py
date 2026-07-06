"""Buffer append job handler — processes append_buffer jobs.

Adds a leaf (created from a chunk) to the appropriate buffer
and checks if sealing is needed. In Phase 2, append_buffer is
typically handled inline by SourceTree.add_chunk, but this
handler exists for queue-based processing.
"""

from __future__ import annotations

import json
import logging
import sqlite3

from memory_tree.lifecycle.buffer import Buffer
from memory_tree.lifecycle.leaf import Leaf
from memory_tree.queue.job import Job

logger = logging.getLogger(__name__)


def handle_append_buffer(job: Job, conn: sqlite3.Connection) -> bool:
    """Handle an append_buffer job.

    Workflow:
    1. Load the leaf from the job payload.
    2. Create or load the buffer for the leaf's tree.
    3. Add the leaf to the buffer.
    4. If the buffer seals, enqueue the seal job (handled by buffer).

    Args:
        job: The append_buffer job instance.
        conn: Database connection.

    Returns:
        True if the leaf was appended successfully.
    """
    payload = job.payload_dict
    chunk_id = payload.get("chunk_id")
    source_id = payload.get("source_id")
    tree_kind = payload.get("tree_kind", "source")

    if not chunk_id:
        logger.error("Append buffer job %d has no chunk_id", job.job_id)
        return False

    # Check the chunk exists
    chunk_row = conn.execute(
        "SELECT chunk_id FROM chunks WHERE chunk_id = ?", (chunk_id,)
    ).fetchone()
    if chunk_row is None:
        logger.error("Append buffer job %d: chunk %s not found", job.job_id, chunk_id)
        return False

    # Create/load the leaf
    leaf = Leaf.from_chunk(conn, chunk_id, source_id or "")
    if leaf is None:
        logger.error(
            "Append buffer job %d: could not create leaf for chunk %s",
            job.job_id,
            chunk_id,
        )
        return False

    # Admit the leaf if still pending
    if leaf.state == "pending_extraction":
        if not leaf.admit(conn):
            leaf.drop(conn)
            logger.info(
                "Append buffer job %d: leaf %s dropped (below threshold)",
                job.job_id,
                leaf.leaf_id,
            )
            return True  # Not an error — just below threshold

    # Add to buffer
    tree_key = payload.get("tree_key", source_id or "")
    buffer = Buffer(tree_kind, tree_key, conn)
    result = buffer.add_leaf(leaf)

    logger.info(
        "Append buffer job %d: leaf %s added to buffer %s (sealed=%s)",
        job.job_id,
        leaf.leaf_id,
        tree_key,
        result.sealed,
    )
    return True
