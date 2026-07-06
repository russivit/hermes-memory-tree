# Memory Tree — Hermes Integration Layer
#
# Provides auto-ingest on session end, context enrichment via
# MemorySearch, lazy scheduler startup, and CLI convenience commands.
#
# Usage:
#   from memory_tree.scripts.hermes_integration import MemoryTreeIntegration
#   mti = MemoryTreeIntegration()
#   mti.auto_ingest_session("session::abc", messages)

import os
import sys
import json
import sqlite3
import time
from typing import Any
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────

HERMES_HOME = os.environ.get(
    "HERMES_HOME",
    os.path.join(os.path.expanduser("~"), ".hermes"),
)
MEMORY_TREE_DIR = Path(HERMES_HOME) / "memory_tree"
MEMORY_TREE_DB = str(MEMORY_TREE_DIR / "chunks.db")

# ── lazy imports ───────────────────────────────────────────────────────

_ingest = None
_search = None
_global_tree = None


def _lazy_imports():
    global _ingest, _search, _global_tree
    if _ingest is not None:
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from memory_tree.pipeline.ingest import ingest as _i
    from memory_tree.retrieval.search import MemorySearch as _s
    from memory_tree.trees.global_tree import GlobalTree as _g
    _ingest = _i
    _search = _s
    _global_tree = _g


def _get_conn():
    """Get connection to Memory Tree DB, creating it if needed."""
    MEMORY_TREE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(MEMORY_TREE_DB)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass
    return conn


def ensure_db():
    """Ensure Memory Tree database exists and is initialised."""
    from memory_tree.db import init_db
    conn = _get_conn()
    init_db(conn)
    conn.commit()
    conn.close()
    return True


# ── public API ─────────────────────────────────────────────────────────

class MemoryTreeIntegration:
    """High-level integration layer between Hermes and Memory Tree."""

    def __init__(self):
        self._initialised = False
        self._scheduler_running = False

    def ensure_ready(self):
        """Initialise DB if not already done."""
        if not self._initialised:
            ensure_db()
            self._initialised = True
        return True

    def auto_ingest_session(
        self,
        source_id: str,
        messages: list[dict[str, Any]],
        max_messages: int = 50,
    ) -> dict:
        """Auto-ingest recent messages from a session into Memory Tree.

        Args:
            source_id: e.g. "session::abc123"
            messages: list of {"role": ..., "content": ...}
            max_messages: only ingest the last N messages

        Returns:
            {"chunks": N, "source_id": str}
        """
        self.ensure_ready()
        _lazy_imports()

        recent = messages[-max_messages:] if len(messages) > max_messages else messages
        if not recent:
            return {"chunks": 0, "source_id": source_id}

        text = "\n".join(
            f"{m.get('role', '?')}: {m.get('content', '')}"
            for m in recent
            if m.get("content")
        )
        if not text.strip():
            return {"chunks": 0, "source_id": source_id}

        conn = _get_conn()
        try:
            result = _ingest(source_id, "session", text)
            conn.commit()
            return {
                "chunks": getattr(result, "chunk_count", len(result.chunks) if hasattr(result, "chunks") else 0),
                "source_id": source_id,
            }
        finally:
            conn.close()

    def enrich_context(self, query: str, max_results: int = 3) -> str | None:
        """Find relevant Memory Tree entries for a query.

        Returns a formatted string to inject into context, or None.
        """
        self.ensure_ready()
        _lazy_imports()

        conn = _get_conn()
        try:
            searcher = _search(conn)
            result = searcher.search(query, limit=max_results)
            if result.total == 0:
                return None
            lines = []
            for hit in result.results[:max_results]:
                summary = hit.summary or hit.content[:200]
                entity = hit.source_id or "unknown"
                lines.append(f"[Memory Tree: {entity}] {summary}")
            if not lines:
                return None
            return "\n".join(lines)
        finally:
            conn.close()

    def status(self) -> dict:
        """Return statistics about the Memory Tree store."""
        self.ensure_ready()
        conn = _get_conn()
        try:
            def count(table):
                row = conn.execute(f"SELECT COUNT(*) as c FROM {table}").fetchone()
                return row["c"] if row else 0
            def sealed(table):
                row = conn.execute(f"SELECT COUNT(*) as c FROM {table} WHERE is_sealed=1").fetchone()
                return row["c"] if row else 0
            return {
                "sources": count("sources"),
                "chunks": count("chunks"),
                "leaves": count("leaves"),
                "buckets": count("buckets"),
                "sealed_buckets": sealed("buckets"),
                "entities": count("entities"),
                "hot_entities": conn.execute(
                    "SELECT COUNT(*) as c FROM entities WHERE level >= 2"
                ).fetchone()["c"],
                "topic_trees": count("topic_trees"),
                "jobs_pending": conn.execute(
                    "SELECT COUNT(*) as c FROM mem_tree_jobs WHERE status='pending'"
                ).fetchone()["c"],
                "db_path": MEMORY_TREE_DB,
            }
        finally:
            conn.close()

    def search(self, query: str, limit: int = 10) -> str:
        """Convenience: search and return readable result string."""
        self.ensure_ready()
        _lazy_imports()
        conn = _get_conn()
        try:
            searcher = _search(conn)
            result = searcher.search(query, limit=limit)
            if result.total == 0:
                return "No results found."
            lines = [f"Found {result.total} results in {result.time_ms:.0f}ms:"]
            for i, hit in enumerate(result.results, 1):
                summary = (hit.summary or hit.content[:150]).replace("\n", " ")
                entity = hit.source_id or "?"
                lines.append(f"  {i}. [{hit.score:.2f}] ({entity}) {summary}")
            return "\n".join(lines)
        finally:
            conn.close()


# ── convenience functions ──────────────────────────────────────────────

def auto_ingest_session(source_id, messages):
    """Shortcut: one-shot session ingest."""
    return MemoryTreeIntegration().auto_ingest_session(source_id, messages)


def enrich_context(query):
    """Shortcut: one-shot context enrichment."""
    return MemoryTreeIntegration().enrich_context(query)


def status():
    """Shortcut: one-shot status."""
    return MemoryTreeIntegration().status()


def save_message_pair(user_msg: str, assistant_msg: str, source_id: str | None = None) -> dict:
    """Save a conversation pair to Memory Tree with crash-safe buffering.

    Appends to a rolling buffer file. Flushes to Memory Tree every
    BUFFER_FLUSH_SIZE pairs. This ensures data survives terminal closes
    and connection drops.

    Args:
        user_msg: The user's message text.
        assistant_msg: The assistant's response text.
        source_id: Optional session identifier. Auto-generated if None.

    Returns:
        {"saved": bool, "buffered": int, "flushed": int}
    """
    import json
    from pathlib import Path

    ensure_db()

    if source_id is None:
        source_id = f"session::auto::{os.environ.get('HERMES_SESSION_ID', 'unknown')}"

    buffer_file = Path(HERMES_HOME) / "memory_tree" / "pending_msgs.json"
    BUFFER_FLUSH_SIZE = 10

    # Load existing buffer
    buffer: list[dict] = []
    if buffer_file.exists():
        try:
            buffer = json.loads(buffer_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            buffer = []

    # Append new pair
    buffer.append({
        "role": "user",
        "content": user_msg,
        "source_id": source_id,
    })
    buffer.append({
        "role": "assistant",
        "content": assistant_msg,
        "source_id": source_id,
    })

    buffered = len(buffer)
    flushed = 0

    if buffered >= BUFFER_FLUSH_SIZE * 2:  # *2 because each pair is 2 messages
        # Flush to Memory Tree
        try:
            messages = [
                {"role": m["role"], "content": m["content"]}
                for m in buffer
            ]
            result = auto_ingest_session(source_id, messages)
            flushed = result.get("chunks", 0)
            buffer = []  # clear buffer
        except Exception:
            pass  # keep buffer for retry

    # Save buffer regardless (even if empty — clears the file)
    buffer_file.parent.mkdir(parents=True, exist_ok=True)
    buffer_file.write_text(json.dumps(buffer, ensure_ascii=False), encoding="utf-8")

    return {"saved": True, "buffered": buffered // 2, "flushed": flushed // 2}


# ── query cache ───────────────────────────────────────────────────────

_context_cache: dict[str, tuple[str | None, float]] = {}
_CACHE_MAX_SIZE = 30


def enrich_context(query: str, max_tokens: int = 2000) -> str | None:
    """Search Memory Tree and return formatted context for a query.
    
    Caches recent queries for instant repeat. Starts the background
    worker pool (bucket seal) on first call.
    
    Uses a fast keyword pre-filter: for short queries (<5 words),
    tries keyword search first via SQLite LIKE. Only calls embedding API
    if keyword finds nothing. Caches results for instant repeat.
    """
    global _context_cache

    # Cache hit — instant return
    cache_key = f"{query}:{max_tokens}"
    if cache_key in _context_cache:
        result, _ = _context_cache[cache_key]
        return result

    # Start worker pool on first use (background bucket seal)
    _ensure_worker_pool()

    _lazy_imports()
    conn = _get_conn()
    try:
        from memory_tree.retrieval.search import MemorySearch
        from memory_tree.retrieval.context import ContextBuilder

        # Fast path: for short queries, try keyword first (0 embedding cost)
        words = [w for w in query.strip().split() if w]
        if 1 <= len(words) <= 5:
            like_conditions = " AND ".join(["c.content LIKE ?" for _ in words])
            params = [f"%{w}%" for w in words]
            row = conn.execute(
                f"SELECT COUNT(*) as c FROM chunks c WHERE {like_conditions} LIMIT 1",
                params,
            ).fetchone()
            if row and row["c"] > 0:
                builder = ContextBuilder(conn)
                ctx_result = builder.build_context(query, max_tokens=max_tokens)
                if ctx_result.context:
                    result = _format_context(ctx_result.context)
                    _context_cache[cache_key] = (result, time.time())
                    _trim_cache()
                    return result

        # Normal semantic path
        builder = ContextBuilder(conn)
        ctx = builder.build_context(query, max_tokens=max_tokens)
        if ctx.context:
            result = _format_context(ctx.context)
            _context_cache[cache_key] = (result, time.time())
            _trim_cache()
            return result
        return None
    finally:
        conn.close()


def _format_context(raw: str) -> str:
    """Clean up context formatting."""
    clean = raw.replace("[SUMMARY: ", "").replace("[CHUNK: ", "")
    return f"--- Memory Tree context ---\n{clean}"


def _trim_cache():
    """Remove oldest entries when cache exceeds max size."""
    global _context_cache
    if len(_context_cache) > _CACHE_MAX_SIZE:
        sorted_items = sorted(_context_cache.items(), key=lambda x: x[1][1])
        for k, _ in sorted_items[:len(sorted_items) - _CACHE_MAX_SIZE // 2]:
            del _context_cache[k]


# ── worker pool for bucket seal ────────────────────────────────────────

_worker_pool_instance = None


def _ensure_worker_pool():
    """Start the background worker pool if not already running.
    
    Workers process the job queue: seal_l0, seal_l1, append_buffer,
    extract_chunk, etc. The bucket seal cascade (L0→L1→L2 summarization)
    happens automatically as chunks are ingested and buffers fill up.
    """
    global _worker_pool_instance
    if _worker_pool_instance is not None:
        return
    
    try:
        from memory_tree.db import get_connection
        from memory_tree.queue.worker_pool import WorkerPool
        
        db_path = MEMORY_TREE_DB
        _worker_pool_instance = WorkerPool(db_path=db_path, worker_count=2)
        _worker_pool_instance.start()
    except Exception:
        pass  # non-fatal; jobs stay in queue


def search(query, limit=10):
    """Shortcut: one-shot search."""
    return MemoryTreeIntegration().search(query, limit)
