"""Topic Tree — lazy, per-entity memory tree built only for hot entities.

When an entity reaches hotness level >= 2, a Topic Tree is constructed
by collecting all chunks mentioning that entity and organizing them into
a hierarchical bucket structure (L0 → L1 → L2).

The Topic Tree reuses the same Bucket/Buffer infrastructure as SourceTree.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any

from memory_tree.config import BUFFER_SEAL_THRESHOLD, MAX_DEPTH
from memory_tree.lifecycle.bucket import Bucket
from memory_tree.lifecycle.buffer import Buffer
from memory_tree.lifecycle.leaf import Leaf
from memory_tree.utils.time_utils import now_utc

logger = logging.getLogger(__name__)


def _topic_tree_id(entity_name: str) -> str:
    """Generate the topic tree ID for an entity."""
    return f"topic::{entity_name}"


class TopicTree:
    """Lazy, per-entity Topic Tree for hot entities.
    
    Built only when an entity reaches hotness level >= 2. Collects
    all chunks that mention the entity and organizes them into a
    hierarchical bucket cascade.
    
    Attributes:
        entity_name: The tracked entity name.
        tree_id: Topic tree identifier.
        root_bucket: Root (highest-level) bucket, or None.
        leaf_count: Total leaf count.
        depth: Current tree depth.
        hotness: Current hotness score.
        _conn: Database connection.
        _buffer: L0 buffer for this topic.
        _row_loaded: Whether state was loaded from DB.
    """
    
    def __init__(self, entity_name: str, conn: sqlite3.Connection) -> None:
        self.entity_name = entity_name
        self.tree_id = _topic_tree_id(entity_name)
        self._conn = conn
        
        self.root_bucket: Bucket | None = None
        self.leaf_count: int = 0
        self.depth: int = 0
        self.hotness: float = 0.0
        
        # Ensure topic_trees row exists
        self._ensure_topic_tree()
        
        # Load state from DB
        self._load_state()
        
        # L0 buffer
        self._buffer = Buffer("topic", entity_name, conn)
    
    def _ensure_topic_tree(self) -> None:
        """Ensure the topic_trees row exists."""
        self._conn.execute(
            """INSERT OR IGNORE INTO topic_trees
               (tree_id, entity_name, leaf_count, depth, hotness, created_at)
               VALUES (?, ?, 0, 0, 0.0, ?)""",
            (self.tree_id, self.entity_name, now_utc()),
        )
        self._conn.commit()
    
    def _load_state(self) -> None:
        """Load current tree state from database."""
        row = self._conn.execute(
            "SELECT * FROM topic_trees WHERE tree_id = ?",
            (self.tree_id,),
        ).fetchone()
        if row is None:
            return
        self.leaf_count = row["leaf_count"]
        self.depth = row["depth"]
        self.hotness = row["hotness"]
        
        root_id = row["root_bucket"]
        if root_id:
            self.root_bucket = Bucket.load(root_id, self._conn)
    
    def _save_state(self) -> None:
        """Persist current tree state to database."""
        self._conn.execute(
            """UPDATE topic_trees SET
               root_bucket = ?, leaf_count = ?,
               depth = ?, hotness = ?, last_updated = ?
               WHERE tree_id = ?""",
            (
                self.root_bucket.bucket_id if self.root_bucket else None,
                self.leaf_count,
                self.depth,
                self.hotness,
                now_utc(),
                self.tree_id,
            ),
        )
        self._conn.commit()
    
    @classmethod
    def build(cls, entity_name: str, conn: sqlite3.Connection) -> TopicTree | None:
        """Build a Topic Tree for a hot entity.
        
        Checks that the entity is hot (level >= 2), then creates the
        tree and adds all existing chunks for that entity.
        
        Args:
            entity_name: Entity name.
            conn: Database connection.
        
        Returns:
            TopicTree instance, or None if entity is not hot.
        """
        # Load hotness tracker to check entity state
        from memory_tree.trees.hotness import HotnessTracker
        tracker = HotnessTracker(conn)
        entity = tracker.get_entity(entity_name)
        
        if entity is None:
            logger.warning("Cannot build topic tree: entity %s not found", entity_name)
            return None
        
        if entity.level < 2:
            logger.info(
                "Cannot build topic tree: entity %s at level %d (need >= 2)",
                entity_name, entity.level,
            )
            return None
        
        # Create the tree
        tree = cls(entity_name, conn)
        
        # Find all chunks for this entity
        chunks = tracker.get_chunks_for_entity(entity_name, limit=500)
        logger.info(
            "Building topic tree for %s with %d chunks",
            entity_name, len(chunks),
        )
        
        # Add each chunk as a leaf to the buffer
        for chunk_info in chunks:
            tree._add_chunk_as_leaf(chunk_info["chunk_id"])
        
        # Mark entity as topic-built
        conn.execute(
            "UPDATE entities SET is_topic_built = 1 WHERE entity_name = ?",
            (entity_name,),
        )
        conn.commit()
        
        tree._save_state()
        
        return tree
    
    def _add_chunk_as_leaf(self, chunk_id: str) -> None:
        """Add a chunk as a leaf to the topic tree buffer.
        
        Creates a leaf entry and adds it to the L0 buffer.
        Automatically admits the leaf (pending_extraction → admitted) first.
        
        Args:
            chunk_id: Chunk identifier.
        """
        # Load/create the leaf via Leaf.from_chunk
        leaf_loaded = Leaf.from_chunk(self._conn, chunk_id, self.entity_name)
        if leaf_loaded is None:
            logger.warning("Could not load leaf for chunk %s", chunk_id)
            return
        
        # Admit the leaf (pending_extraction → admitted)
        if leaf_loaded.state == "pending_extraction":
            admitted = leaf_loaded.admit(self._conn)
            if not admitted:
                logger.debug(
                    "Leaf for chunk %s below admission threshold — adding directly to buffer",
                    chunk_id,
                )
                # Still add as buffering — topic trees bypass admission for tracked entities
                leaf_loaded.state = "admitted"
                leaf_loaded._persist(self._conn)
        
        if leaf_loaded.state != "admitted":
            logger.warning("Leaf for chunk %s in state %s, expected admitted", chunk_id, leaf_loaded.state)
            return
        
        # Add to buffer
        result = self._buffer.add_leaf(leaf_loaded)
        self.leaf_count += 1
        
        if result.sealed and result.bucket_id is not None:
            self._handle_cascade(result.bucket_id)
    
    def _handle_cascade(self, bucket_id: str | None) -> None:
        """Handle cascade after a bucket was sealed.
        
        Args:
            bucket_id: The sealed bucket ID.
        """
        if bucket_id is None:
            return
        
        bucket = Bucket.load(bucket_id, self._conn)
        if bucket is None:
            return
        
        if bucket.level >= MAX_DEPTH:
            self._save_state()
            return
        
        # Enqueue seal job for this bucket
        self._enqueue_seal_job(bucket.bucket_id, bucket.level)
        self._save_state()
    
    def _enqueue_seal_job(self, bucket_id: str, level: int) -> None:
        """Enqueue a seal job for the worker pool.
        
        Args:
            bucket_id: Bucket to summarise.
            level: Level of the bucket.
        """
        kind = f"seal_l{level}"
        dedupe_key = f"{kind}::{bucket_id}"
        self._conn.execute(
            """INSERT OR IGNORE INTO mem_tree_jobs
               (kind, dedupe_key, payload, status, priority, max_retries, created_at)
               VALUES (?, ?, ?, 'pending', 1, ?, ?)""",
            (kind, dedupe_key, json.dumps({"bucket_id": bucket_id}), 3, now_utc()),
        )
        self._conn.commit()
    
    def add_chunk(self, chunk_id: str) -> bool:
        """Add a chunk to the topic tree.
        
        Args:
            chunk_id: Chunk to add.
        
        Returns:
            True if added successfully.
        """
        chunk_row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if chunk_row is None:
            return False
        
        old_count = self.leaf_count
        self._add_chunk_as_leaf(chunk_id)
        self._save_state()
        return self.leaf_count > old_count
    
    def get_summary(self, level: int = 1) -> str | None:
        """Get the summary at a given level.
        
        Args:
            level: Level to query (1 or 2 for topic trees — L0 has no summary).
        
        Returns:
            Summary text, or None if not available.
        """
        if level < 1 or level > MAX_DEPTH:
            return None
        
        row = self._conn.execute(
            """SELECT bucket_id FROM buckets
               WHERE tree_kind = 'topic' AND tree_key = ? AND level = ?
               AND is_sealed = 1 ORDER BY seq DESC LIMIT 1""",
            (self.entity_name, level),
        ).fetchone()
        if row is None:
            return None
        
        bucket = Bucket.load(row["bucket_id"], self._conn)
        return bucket.summary_text if bucket else None
    
    def get_leaf_count(self) -> int:
        """Get total leaf count.
        
        Returns:
            Number of leaves in this topic tree.
        """
        return self.leaf_count
    
    def get_depth(self) -> int:
        """Get the current depth of the tree.
        
        Returns:
            Depth (0 = only L0, 1 = L0+L1, 2 = L0+L1+L2).
        """
        return self.depth
    
    def get_tree_id(self) -> str:
        """Get the tree identifier.
        
        Returns:
            Tree ID string.
        """
        return self.tree_id
