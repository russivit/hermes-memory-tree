"""Curator agent — deduplication, consolidation, and stale-entity cleanup."""

from memory_tree.curator.curator import CuratorAgent
from memory_tree.curator.curator_job import handle_curator_job

__all__ = ["CuratorAgent", "handle_curator_job"]
