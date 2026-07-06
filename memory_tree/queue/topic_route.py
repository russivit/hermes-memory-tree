"""Topic routing job handler — rebuilds topic trees for hot entities.

Handles 'topic_route' jobs in the memory tree worker pool.
Verifies the entity is still hot, collects all sealed chunks for it,
and builds/rebuilds the TopicTree.
"""

from __future__ import annotations

import logging
import sqlite3

from memory_tree.queue.job import Job
from memory_tree.trees.hotness import HotnessTracker
from memory_tree.trees.topic import TopicTree

logger = logging.getLogger(__name__)


def handle_topic_route(job: Job, conn: sqlite3.Connection) -> bool:
    """Handle a topic_route job.

    Workflow:
    1. Get entity_name from job payload.
    2. Verify entity still hot (level >= 2).
    3. Find all sealed chunks for the entity.
    4. Build (or rebuild) the TopicTree.
    5. Mark entity.is_topic_built = True.

    Args:
        job: The topic_route job instance.
        conn: Database connection.

    Returns:
        True if topic tree was built successfully.
    """
    payload = job.payload_dict
    entity_name = payload.get("entity_name")

    if not entity_name:
        logger.error("Topic route job %d has no entity_name", job.job_id)
        return False

    # Check entity still exists and is hot
    tracker = HotnessTracker(conn)
    entity = tracker.get_entity(entity_name)

    if entity is None:
        logger.warning(
            "Topic route job %d: entity %s not found (may have been pruned)",
            job.job_id, entity_name,
        )
        return False

    if entity.level < 2:
        logger.info(
            "Topic route job %d: entity %s is no longer hot (level=%d, need >= 2)",
            job.job_id, entity_name, entity.level,
        )
        # Still build even if level dropped? No — only build for hot entities.
        return False

    # Find all chunks mentioning this entity (sealed and unsealed)
    # Only include chunks from sealed leaves or admitted leaves
    chunk_rows = conn.execute(
        """SELECT c.chunk_id
           FROM chunks c
           JOIN chunk_entities ce ON c.chunk_id = ce.chunk_id
           JOIN entities e ON ce.entity_id = e.entity_id
           WHERE e.entity_name = ?
           ORDER BY ce.extracted_at ASC""",
        (entity_name,),
    ).fetchall()

    if not chunk_rows:
        logger.info(
            "Topic route job %d: no chunks found for entity %s",
            job.job_id, entity_name,
        )
        return False

    chunk_ids = [r["chunk_id"] for r in chunk_rows]
    logger.info(
        "Topic route job %d: building topic tree for %s with %d chunks",
        job.job_id, entity_name, len(chunk_ids),
    )

    # Build the topic tree
    tree = TopicTree.build(entity_name, conn)
    if tree is None:
        logger.error(
            "Topic route job %d: TopicTree.build returned None for %s",
            job.job_id, entity_name,
        )
        return False

    # Mark entity as topic-built (should already be set by TopicTree.build,
    # but ensure it)
    conn.execute(
        "UPDATE entities SET is_topic_built = 1 WHERE entity_name = ?",
        (entity_name,),
    )
    conn.commit()

    logger.info(
        "Topic route job %d: topic tree built for %s (leaf_count=%d, depth=%d)",
        job.job_id, entity_name, tree.get_leaf_count(), tree.get_depth(),
    )

    return True


def handle_topic_rebuild(conn: sqlite3.Connection, entity_name: str) -> bool:
    """Rebuild a topic tree for an entity (convenience function).

    Can be called directly (not via job queue) when new chunks are
    added for an already-hot entity.

    Args:
        conn: Database connection.
        entity_name: Entity name.

    Returns:
        True if rebuild succeeded.
    """
    tracker = HotnessTracker(conn)
    entity = tracker.get_entity(entity_name)

    if entity is None:
        logger.warning("Cannot rebuild topic tree: entity %s not found", entity_name)
        return False

    if entity.level < 2:
        logger.info(
            "Cannot rebuild topic tree: entity %s at level %d",
            entity_name, entity.level,
        )
        return False

    tree = TopicTree.build(entity_name, conn)
    if tree is None:
        return False

    return True


def get_hot_entities_awaiting_topic(conn: sqlite3.Connection) -> list[str]:
    """Get names of hot entities that do not yet have a topic tree.

    Useful for batch processing or startup recovery.

    Args:
        conn: Database connection.

    Returns:
        List of entity names that are hot but have no topic tree.
    """
    rows = conn.execute(
        """SELECT entity_name FROM entities
           WHERE level >= 2 AND is_topic_built = 0
           ORDER BY hotness_score DESC""",
    ).fetchall()
    return [r["entity_name"] for r in rows]
