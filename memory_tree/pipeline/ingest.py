"""Orchestrator for the ingest pipeline: canonicalize -> chunk -> score -> persist -> enqueue."""

from __future__ import annotations

import json
import logging
from typing import Any, NamedTuple, Optional

from memory_tree.config import CHUNK_MAX_TOKENS, MEMORY_TREE_DB
from memory_tree.db import get_connection, init_db, get_or_create_source
from memory_tree.pipeline.canonicalize import canonicalize
from memory_tree.pipeline.chunk import chunk_text
from memory_tree.pipeline.scorer import fast_score
from memory_tree.utils.hash import content_hash
from memory_tree.utils.id_gen import generate_chunk_id
from memory_tree.utils.token_counter import count_tokens
from memory_tree.utils.time_utils import now_utc

logger = logging.getLogger(__name__)


class IngestResult(NamedTuple):
    """Result of an ingest operation."""

    source_id: str
    chunk_count: int
    job_count: int
    byte_size: int
    dedup_count: int = 0


def ingest(
    source_id: str,
    source_type: str,
    content: str,
    metadata: Optional[dict[str, Any]] = None,
    db_path: Optional[str] = None,
    skip_dedup: bool = False,
) -> IngestResult:
    """Full ingest pipeline: canonicalize -> chunk -> score -> persist -> enqueue.

    Args:
        source_id: Unique source identifier (format: 'session::<id>' or 'file::<path>').
        source_type: Type of source ('session', 'file', 'manual').
        content: Raw text content to ingest.
        metadata: Optional metadata dict (title, uri, etc.).
        db_path: Override path to the SQLite database (default: MEMORY_TREE_DB from config).
        skip_dedup: If True, skip content-hash deduplication (default: False).

    Returns:
        IngestResult with source_id, chunk_count, job_count, byte_size, dedup_count.
    """
    if metadata is None:
        metadata = {}

    # 1. Canonicalize
    canon = canonicalize(content)
    if not canon.canonicalized:
        return IngestResult(source_id=source_id, chunk_count=0, job_count=0, byte_size=0)

    # 2. Chunk
    chunks = chunk_text(canon.canonicalized, max_tokens=CHUNK_MAX_TOKENS)
    if not chunks:
        return IngestResult(
            source_id=source_id, chunk_count=0, job_count=0, byte_size=canon.byte_size
        )

    # 3. Score each chunk
    scored_chunks = [(chunk, fast_score(chunk.content)) for chunk in chunks]

    # 4. Persist to SQLite
    db = db_path or MEMORY_TREE_DB
    conn = get_connection(db)
    init_db(conn)

    # Get or create source
    source = get_or_create_source(
        conn,
        source_id,
        source_type,
        title=metadata.get("title"),
        uri=metadata.get("uri"),
        byte_size=canon.byte_size,
        token_count=count_tokens(canon.canonicalized),
        metadata=json.dumps(metadata),
    )

    # Batch write chunks (batch size 100)
    BATCH_SIZE = 100
    chunk_ids: list[str] = []
    dedup_count: int = 0
    now = now_utc()

    for i in range(0, len(scored_chunks), BATCH_SIZE):
        batch = scored_chunks[i : i + BATCH_SIZE]
        for chunk, score in batch:
            chunk_id = generate_chunk_id(chunk.content)

            # Content-hash dedup check
            if not skip_dedup:
                h = content_hash(chunk.content)
                existing = conn.execute(
                    "SELECT 1 FROM content_hashes WHERE sha256_hash = ?", (h,)
                ).fetchone()
                if existing:
                    dedup_count += 1
                    logger.debug(
                        "Skipping duplicate chunk %s (hash: %s...)",
                        chunk_id, h[:16],
                    )
                    continue

            chunk_ids.append(chunk_id)
            conn.execute(
                """INSERT OR IGNORE INTO chunks
                   (chunk_id, source_id, seq_index, content, canonicalized,
                    token_count, score_fast, language, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    chunk_id,
                    source_id,
                    chunk.seq_index,
                    chunk.content,
                    chunk.content,
                    chunk.token_count,
                    score,
                    "unknown",
                    now,
                ),
            )

            # Record content hash for dedup tracking
            if not skip_dedup:
                conn.execute(
                    "INSERT OR IGNORE INTO content_hashes (sha256_hash, chunk_id, source_id) VALUES (?, ?, ?)",
                    (h, chunk_id, source_id),
                )

        conn.commit()

    # Rebuild FTS5 index to ensure content-sync (INSERT OR IGNORE can skip FTS triggers)
    try:
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    except sqlite3.OperationalError:
        pass

    # Generate embeddings for new chunks (async-compatible, best-effort)
    try:
        from memory_tree.utils.embeddings import embed_batch, serialize_embedding
        texts = []
        id_map = []  # (chunk_id, text)
        for cid in chunk_ids:
            row = conn.execute(
                "SELECT content FROM chunks WHERE chunk_id = ?", (cid,)
            ).fetchone()
            if row and row["content"]:
                texts.append(row["content"])
                id_map.append(cid)

        if texts:
            vectors = embed_batch(texts)
            if vectors:
                for cid, vec in zip(id_map, vectors):
                    blob = serialize_embedding(vec)
                    conn.execute(
                        "INSERT OR REPLACE INTO chunk_embeddings "
                        "(chunk_id, embedding, dimensions) VALUES (?, ?, ?)",
                        (cid, blob, len(vec)),
                    )
                conn.commit()
    except Exception:
        pass  # embedding failure is non-fatal; keyword search still works

    # Create leaves for each chunk
    for chunk_id in chunk_ids:
        leaf_id = f"leaf::{chunk_id}"
        conn.execute(
            """INSERT OR IGNORE INTO leaves (leaf_id, chunk_id, state, created_at, updated_at)
               VALUES (?, ?, 'pending_extraction', ?, ?)""",
            (leaf_id, chunk_id, now, now),
        )
    conn.commit()

    # 5. Enqueue extract_chunk jobs (with dedupe_key)
    job_count = 0
    for chunk_id in chunk_ids:
        dedupe_key = f"extract::{chunk_id}"
        payload = json.dumps({"chunk_id": chunk_id, "source_id": source_id})
        conn.execute(
            """INSERT OR IGNORE INTO mem_tree_jobs
               (kind, dedupe_key, payload, status, priority, max_retries, created_at)
               VALUES (?, ?, ?, 'pending', 0, ?, ?)""",
            ("extract_chunk", dedupe_key, payload, 3, now),
        )
        job_count += 1
    conn.commit()

    # 6. Add chunks to Global Tree (Phase 4)
    from memory_tree.trees.global_tree import GlobalTree
    global_tree = GlobalTree(conn)
    for chunk_id, chunk_content in zip(chunk_ids, [c.content for c in chunks]):
        global_tree.add_chunk(chunk_id, chunk_content)

    conn.close()

    return IngestResult(
        source_id=source_id,
        chunk_count=len(chunks),
        job_count=job_count,
        byte_size=canon.byte_size,
        dedup_count=dedup_count,
    )
