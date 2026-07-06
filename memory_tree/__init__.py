"""Memory Tree — hierarchical long-term memory for Hermes Agent.

Exports the full public API: Phase 1 (Ingest Pipeline), Phase 2
(Memory Tree Core), Phase 3 (Hotness Tracking, Topic Trees,
& Async Queue Handlers), Phase 4 (Global Tree, Digest, Scheduler),
and Phase 5 (Retrieval & Export).
"""

from memory_tree.pipeline.canonicalize import canonicalize
from memory_tree.pipeline.chunk import chunk_text
from memory_tree.pipeline.scorer import fast_score
from memory_tree.pipeline.ingest import ingest

from memory_tree.lifecycle.leaf import Leaf
from memory_tree.lifecycle.buffer import Buffer, BufferAddResult
from memory_tree.lifecycle.bucket import Bucket
from memory_tree.lifecycle.sealer import Sealer, SealResult

from memory_tree.trees.source import SourceTree, CascadeResult

from memory_tree.queue.job import Job
from memory_tree.queue.worker_pool import WorkerPool, Worker
from memory_tree.queue.extract_chunk import (
    handle_extract_chunk,
    extract_entities_from_text,
    EntityCandidate,
)
from memory_tree.queue.topic_route import handle_topic_route

# Phase 4: Global Tree, Daily Digest, Scheduler
from memory_tree.trees.global_tree import GlobalTree, GlobalAddResult
from memory_tree.pipeline.digester import Digester, DigestResult
from memory_tree.queue.digest_daily import handle_digest_daily
from memory_tree.queue.flush_stale import handle_flush_stale
from memory_tree.queue.scheduler import Scheduler, SimpleScheduler

from memory_tree.utils.llm import LLMSemaphore, call_llm

from memory_tree.trees.hotness import HotnessTracker, EntityResult, EntityInfo
from memory_tree.trees.topic import TopicTree

# Phase 5: Provenance
from memory_tree.trees.provenance import ProvenanceTracker, ProvenanceEvent, ProvenanceEdge

# Phase 5: Retrieval
from memory_tree.retrieval.search import MemorySearch, SearchHit, SearchResult
from memory_tree.retrieval.drill_down import DrillDown, TreeInfo, LevelInfo, BucketInfo, Leaf
from memory_tree.retrieval.topic_lookup import TopicLookup, TopicInfo
from memory_tree.retrieval.fetch import ChunkFetcher, ChunkData
from memory_tree.retrieval.context import ContextBuilder, ContextResult

# Phase 5: Export
from memory_tree.export.vault_exporter import VaultExporter, ExportSummary
from memory_tree.export.templates import (
    DAILY_TEMPLATE, TOPIC_TEMPLATE, SOURCE_TEMPLATE, INDEX_TEMPLATE,
)

__all__ = [
    # Phase 1: Ingest Pipeline
    "canonicalize",
    "chunk_text",
    "fast_score",
    "ingest",
    # Phase 2: Memory Tree Core
    "Leaf",
    "Buffer",
    "BufferAddResult",
    "Bucket",
    "Sealer",
    "SealResult",
    "SourceTree",
    "CascadeResult",
    "Job",
    "WorkerPool",
    "Worker",
    "LLMSemaphore",
    "call_llm",
    # Phase 3: Hotness Tracking, Topic Trees, & Async Queue Handlers
    "HotnessTracker",
    "EntityResult",
    "EntityInfo",
    "TopicTree",
    "handle_extract_chunk",
    "extract_entities_from_text",
    "EntityCandidate",
    "handle_topic_route",
    # Phase 4: Global Tree, Digest, Scheduler
    "GlobalTree",
    "GlobalAddResult",
    "Digester",
    "DigestResult",
    "handle_digest_daily",
    "handle_flush_stale",
    "Scheduler",
    "SimpleScheduler",
    # Phase 5: Provenance
    "ProvenanceTracker",
    "ProvenanceEvent",
    "ProvenanceEdge",
    # Phase 5: Retrieval
    "MemorySearch",
    "SearchHit",
    "SearchResult",
    "DrillDown",
    "TreeInfo",
    "LevelInfo",
    "BucketInfo",
    "Leaf",
    "TopicLookup",
    "TopicInfo",
    "ChunkFetcher",
    "ChunkData",
    "ContextBuilder",
    "ContextResult",
    # Phase 5: Export
    "VaultExporter",
    "ExportSummary",
    "DAILY_TEMPLATE",
    "TOPIC_TEMPLATE",
    "SOURCE_TEMPLATE",
    "INDEX_TEMPLATE",
]
