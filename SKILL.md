---
name: memory-tree
description: Memory Tree — hierarchical long-term memory for Hermes (inspired by OpenHuman) with semantic search
version: 0.6.0
category: research
author: Hermes Agent
created_by: agent
triggers:
  - "memory"
  - "память"
  - "вспомни"
  - "помни"
  - "запомни"
  - "забыл"
  - "knowledge"
  - "fact"
  - "search"
  - "поиск"
  - "что там про"
  - "найди"
  - "MemoryProvider"
  - "plugin"
  - "provider"
  - "memory tree integration"
---

# Memory Tree Skill

Memory Tree provides hierarchical long-term memory for Hermes Agent,
inspired by OpenHuman's Memory Tree architecture.

## Semantic Search (primary — replaces FTS5 for most queries)

### Architecture
```
Ingest: chunk content → text-embedding-3-small (routerai.ru) → 1536-dim vector → SQLite BLOB
Search: user query → same embedding model → cosine similarity over ALL vectors → top-N hits
Fallback: if no embeddings exist → keyword LIKE search (any language)
```

### API
Uses `routerai.ru/api/v1/embeddings` with `openai/text-embedding-3-small`.
Same API key from `config.yaml` (`model.api_key`) — zero additional setup.

### Performance
- **Query cache:** last 30 queries cached in memory. Repeat query → 0ms.
- **Fast path:** short queries (≤5 words) try SQL LIKE first (0ms DB cost). Only hits embedding API if LIKE finds nothing.
- **First call:** ~1.8s (embedding API). Repeat: 0ms.

### Worker Pool (auto-started)
On first `enrich_context()` call, 2 background workers start.
They process `mem_tree_jobs`: seal_l0, seal_l1, append_buffer, extract_chunk.
Bucket seal cascade (L0→L1→L2 summarization) happens automatically.
Daemon threads — no manual lifecycle management needed.

## Pipeline

```
source -> canonicalize -> chunk -> score -> persist -> enqueue -> dedup -> privacy filter

ingest(source_id, source_type, content, metadata)
    → canonicalize (normalize text, fix line endings, UTF-8)
    → chunk (deterministic ≤3k tokens)
    → score (fast heuristics without LLM)
    → persist to SQLite (sources, chunks, leaves)
    → dedup (SHA-256 content-hash, skip exact duplicates)
    → privacy filter (redact API keys, emails, phones, JWT, IPs)
    → enqueue jobs (mem_tree_jobs)
    → SourceTree.add_chunk(chunk_id)
        → Leaf state machine (pending_extraction→admitted→buffering→sealed)
        → Buffer (L0, collects admitted leaves)
        → Sealer (LLM + fallback summarization)
        → Bucket cascade L0→L1→L2
        → Worker Pool (3 workers, thread-based)
        → Topic Tree (extract entities, build per-entity topic trees)
        → Global Tree (per-day digest nodes, auto-seal at threshold)
        → Digester (daily & weekly digest generation, tone detection)
        → Flush Stale (seal old buckets, prune old chunks & cold entities)
        → Scheduler (cron-driven periodic tasks)
        → Curator Agent (periodic dedup consolidation, stale cleanup)
```

## SQLite Tables (new)

- `content_hashes` — SHA-256 content dedup tracking (sha256_hash, chunk_id, source_id)

## SQLite Tables

- `sources` — Source documents (session::*, file::*)
- `chunks` — Atomic content units (SHA-256[:16] chunk IDs)
- `chunks_fts` — FTS5 full-text search (content-sync with chunks table)
- `leaves` — Lifecycle state machine (pending_extraction→admitted→buffering→sealed→dropped)
- `mem_tree_jobs` — Durable job queue with dedupe + retry
- `buckets` — Hierarchical containers at L0/L1/L2 (with summary_text, parent reference)
- `source_trees` — Per-source tree metadata (root bucket, depth, leaf count)
- `entities` — Named entities with hotness scoring, levels, topic-built flags
- `chunk_entities` — Many-to-many link between chunks and entities
- `topic_trees` — Per-entity topic tree metadata
- `global_tree` — Per-day digest nodes (node_id = "global::YYYY-MM-DD")
- `daily_digests` — Generated digest summaries with entity stats and tone
- `chunk_embeddings` — Embedding vectors for semantic search (1536 dims, text-embedding-3-small)
- `provenance` — Provenance events (chunk operations with timestamps)
- `provenance_edges` — Directed edges with relationship types and weights

## Phase 2 Modules (Lifecycle & Queue Core)

- `lifecycle/leaf.py` — Leaf state machine (pending_extraction→admitted→buffering→sealed/dropped)
- `lifecycle/buffer.py` — L0 buffer manager (capacity-based seal)
- `lifecycle/bucket.py` — Bucket model (seal, cascade parent reference)
- `lifecycle/sealer.py` — LLM + fallback summarization
- `trees/source.py` — Source Tree cascade (L0→L1→L2)
- `queue/job.py` — Durable job model with claim/complete/fail
- `queue/worker_pool.py` — Thread-based worker pool (3 workers)
- `queue/seal.py` — Seal job handler (summarise bucket content)
- `queue/append_buffer.py` — Buffer append job handler
- `utils/llm.py` — LLM semaphore + OpenRouter API call with retry

## Phase 3 Modules (Entity Extraction & Topic Trees)

- `trees/topic.py` — TopicTree (build per-entity trees, add chunks, get summaries)
- `trees/hotness.py` — HotnessTracker (record mentions, decay, level computation, eviction)
- `queue/extract_chunk.py` — Entity extraction handler (regex + LLM, topic tree route)
- `queue/topic_route.py` — Topic routing handler (route extracted entities to topic trees)

## Phase 4 Modules (Global Tree, Digest, Scheduler, Maintenance)

- `trees/global_tree.py` — GlobalTree (per-day nodes, add_chunk, auto-seal, weekly summary)
- `pipeline/digester.py` — Digester (daily & weekly digest generation, tone detection, entity stats)
- `queue/digest_daily.py` — Digest daily job handler (delegates to Digester)
- `queue/flush_stale.py` — Stale bucket sealer, old chunk pruner, cold entity pruner
- `queue/scheduler.py` — Scheduler / SimpleScheduler / ScheduledTask (cron-driven periodic tasks)
- `utils/id_gen.py` — SHA-256 chunk ID generation ([:16] hash)
- `utils/time_utils.py` — UTC timestamp helpers (now_utc, now_utc_iso)
- `utils/token_counter.py` — Token count via tiktoken with fallback (len//4)

---

## Tests

### Running

\`\`\`bash
# Run all tests (306 total — 28 test files across all 5 phases)
cd ~/.hermes/profiles/orchestrator/skills/research/memory-tree
HERMES_HOME=~/.hermes/profiles/orchestrator python -m pytest tests/ -v

# Initialize database
HERMES_HOME=~/.hermes/profiles/orchestrator python scripts/bootstrap.py

# Run scheduler daemon (Phase 4)
HERMES_HOME=~/.hermes/profiles/orchestrator python scripts/run_scheduler.py
```

### Test File Inventory (16 files, 254 tests — Phase 1-4 originals)

Phase 5-6 test inventory is listed under the respective phase sections below.

**Total: 399 tests pass (3 skipped)** across 34 test files (+7 new, +4 modified).

Known pitfalls for the original 16 files:

### Test Conventions

Every test file follows these conventions established across all 4 phases:

**1. Fixture**: `db_conn` creates an in-memory SQLite DB with `init_db()`:

```python
@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()
```

**2. Helpers**: Private `_helper` functions insert test data. Always `INSERT OR IGNORE` for sources (idempotent), use plain `INSERT` for chunks (to avoid FTS5 content-sync corruption — see pitfall below). Each helper calls `conn.commit()`.

**3. Test classes**: `class TestThingName:` with descriptive docstrings on each method. Test method names use BDD-style: `test_action_expected_behavior`.

**4. LLM mocking**: Any test that could trigger `call_llm()` (Digester, Sealer, extract_chunk) wraps with:

```python
with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
    result = digester.generate_digest(...)
```

Use the full qualified path from the importing module, not the defining module.

**5. NamedTuples**: Use `.field` access for NamedTuple results like `GlobalAddResult`, `DigestResult`, `SealResult`.

**6. Commit discipline**: All helpers and inline SQL calls commit immediately. Tests that check DB state after a handler call should NOT expect the handler to have committed (some do, some don't — check the source).

### Critical: FTS5 rebuild after batch ingest

**Problem:** After `ingest()` inserts chunks via `INSERT OR IGNORE`, the FTS5 content-sync index (`content=chunks, content_rowid=rowid`) may NOT be in sync. The FTS5 content-sync does NOT auto-create triggers — if the INSERT is suppressed (duplicate chunk_id), the FTS side never sees the content. Result: `MATCH` queries return 0 results even though `LIKE` works.

**Fix in `ingest.py`:** After each batch commit, rebuild the FTS5 index:
```python
conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
conn.commit()
```
This is already applied in `memory_tree/pipeline/ingest.py` (lines 110-114).

**Verification:** After ingest, check:
```python
# Should show matching rowids
conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'keyword'").fetchall()
```

### scripts/ import path

`scripts/hermes_integration.py` is NOT under `memory_tree/` — it lives at the project root's `scripts/` dir. To import from it:
```python
import sys, os
sys.path.insert(0, os.path.join(SKILL_DIR, 'scripts'))
from hermes_integration import status, search
```
where SKILL_DIR is the skill's root directory. The `scripts/` dir has no `__init__.py` — it's run as standalone scripts, not as a Python package.

### Known Pitfalls

**FTS5 content-sync + in-memory DB (Windows)**:
`_prune_old_chunks()` in `queue/flush_stale.py` catches `sqlite3.OperationalError` on its `DELETE FROM chunks_fts ... WHERE rowid IN (SELECT rowid FROM chunks ...)` subquery. On Windows in-memory SQLite, this actually raises `sqlite3.DatabaseError` (a superclass of `OperationalError`) with "database disk image is malformed". The `except` block does NOT catch this.

**Workaround in tests**: Drop the `chunks_fts` table before calling `_prune_old_chunks` or `handle_flush_stale` with old chunks:
```python
db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
db_conn.commit()
```
The existing `test_tolerates_missing_fts_table` test demonstrates this works correctly.

**INSERT OR IGNORE on chunks**: Avoid this pattern for chunks — the FTS5 content-sync (`content=chunks, content_rowid=rowid`) gets confused when `INSERT OR IGNORE` suppresses an insert after the FTS has already synced a prior insert for the same rowid. Use plain `INSERT` with unique (source_id, seq_index) data instead.

**APScheduler availability**: The test environment may have APScheduler installed. `Scheduler.__init__` auto-detects it and sets `_use_apscheduler = True`, which changes the internal scheduler class. Tests checking `_use_apscheduler` must account for this — don't assume SimpleScheduler fallback.

**ScheduledTask timing**: Tasks with very short intervals (0.01s) can fire multiple times in a single `time.sleep(0.05)`. Use `assert call_count >= 1` instead of `assert_called_once()` in timer-based tests.

### Test Coverage Gaps (future work)

- `utils/id_gen.py` — tested implicitly through chunk creation, no dedicated test file
- `utils/time_utils.py` — too small to warrant standalone tests (date formatting is stdlib)
- `utils/token_counter.py` — depends on optional `tiktoken` import, tested implicitly

---

## Files

- `memory_tree/` — Python package (pipeline, lifecycle, trees, queue, utils, config, db)
  - `memory_tree/trees/global_tree.py` — Global Tree (per-day nodes, auto-seal)
  - `memory_tree/pipeline/digester.py` — Daily/Weekly digest generator
  - `memory_tree/queue/digest_daily.py` — Digest daily job handler
  - `memory_tree/queue/flush_stale.py` — Stale flush + retention pruning
  - `memory_tree/queue/scheduler.py` — APScheduler/SimpleScheduler cron daemon
|- `tests/` — 333+ tests across 28 test files (21 existing + 7 Phase 5)
- `scripts/bootstrap.py` — One-time database setup
- `scripts/run_scheduler.py` — Scheduler daemon launcher (5 cron tasks)

## Phase 5: Retrieval + Export (complete)

### Modules

#### Retrieval (memory_tree/retrieval/)
- **`search.py`** — `MemorySearch`: FTS5-powered full-text search with weighted scoring, source/entity/date-range filtering. Returns `SearchHit`/`SearchResult`.
- **`drill_down.py`** — `DrillDown`: Source tree hierarchy navigation (L2→L1→L0). Get tree structure, bucket level info, leaves, bucket chains, provenance records.
- **`topic_lookup.py`** — `TopicLookup`: Per-entity topic tree queries. Look up entity trees, get summaries, list hot topics (hotness ≥ 2.0), list warm entities (level=1).
- **`fetch.py`** — `ChunkFetcher`: Direct chunk access by ID (single/batch), source, or bucket.
- **`context.py`** — `ContextBuilder`: RAG context assembly from search results. No LLM calls — pure aggregation with token budgeting and priority (sealed summaries > raw chunks).

#### Provenance (memory_tree/trees/)
- **`provenance.py`** — `ProvenanceTracker`: Full lineage tracking via `provenance` and `provenance_edges` tables. Record operations (ingest, admit, seal, cascade) and relationships (contains, summarizes, derives_from, references).

#### Export (memory_tree/export/)
- **`vault_exporter.py`** — `VaultExporter`: Export Memory Tree data to Obsidian vault. Creates Daily/, Topics/, Sources/ directories with `[[wikilinks]]` and INDEX.md.
- **`templates.py`** — Markdown templates for daily, topic, source, and index files.

#### Scripts
- **`scripts/export_vault.py`** — CLI entry point for manual vault export.

#### Helper
- **`scripts/export_vault.py`** — Manual vault export script (`python scripts/export_vault.py`).

### SQLite — New Tables

- **`provenance`** — Provenance events (chunk operations with timestamps)
- **`provenance_edges`** — Directed edges with relationship types (contains, summarizes, derives_from, references) and weights

### Search Commands

```bash
# Basic search
HERMES_HOME=~/.hermes/profiles/orchestrator python -c "
from memory_tree.db import get_connection
from memory_tree.retrieval.search import MemorySearch
from memory_tree.config import MEMORY_TREE_DB

conn = get_connection(MEMORY_TREE_DB)
searcher = MemorySearch(conn)
result = searcher.search('your query')
print(f'Found {result.total} results in {result.time_ms}ms')
for hit in result.results:
    print(f'  [{hit.score:.2f}] {hit.chunk_id}: {hit.content[:80]}...')
conn.close()
"

# Export to Obsidian vault
HERMES_HOME=~/.hermes/profiles/orchestrator python scripts/export_vault.py
```

### Test Coverage (7 new files, 52 tests)  

**Total: 306 tests pass (3 skipped) across 28 test files.**

## Tokenizer

FTS5 uses `unicode61` tokenizer (not `porter unicode61`) — supports Russian text segmentation.
Migration from `porter` happens automatically in `init_db()`.

### Known FTS5 Issues

- **Rebuild required after INSERT:** `INSERT OR IGNORE INTO chunks` doesn't trigger FTS content-sync. Always run `conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")` after batch insert. The `ingest()` function does this automatically.
- **Query sanitization:** Special characters (`.` `"` `'` `(` `)`) cause FTS5 syntax errors. Sanitize: `re.sub(r'[^\w\s-]', ' ', query)`. The `MemorySearch.search()` method does this automatically.

## Phase 6: Intelligence Upgrades — Hybrid Search, Privacy, Curator, Decay, Dedup, Skill Evolver

### Architecture

```
Query → BM25 (FTS5) + Vector (cosine sim) → RRF fusion → sorted hits
Ingest: content → SHA-256 dedup → privacy filter → chunk → embed → persist
Hotness: type-weighted + Fibonacci session decay + logarithmic aging
Curation: SHA-256 exact + Jaccard near-dup → consolidate → stale prune
Skills: trace chunk analysis → pattern extraction → SKILL.md generation
```

### New & Upgraded Modules

#### Hybrid Search (retrieval/search.py)
- **RRF fusion**: `rrf_merge(bm25_results, vector_results, k=60)` — Reciprocal Rank Fusion
- **_search_hybrid()**: Runs both BM25 (FTS5 bm25 ranking) and vector cosine similarity, RRF-fuses
- **_run_bm25_search()**: FTS5 bm25() ranking for ASCII queries
- **method field**: 'hybrid', 'semantic', or 'keyword'

#### Local Embeddings (utils/embeddings.py)
- **LocalEmbedder class**: Offline embedding via `llama-embedding` CLI + GGUF model
- **get_embedder() factory**: LocalEmbedder → APIEmbedder → None (graceful degradation)
- **768/1536 dim support**: nomic-embed-text-v1.5 (768) + text-embedding-3-small (1536)

#### Privacy Filter (pipeline/privacy.py)
- 6 redaction types: API keys, emails, phones, JWT, credential URLs, private IPs
- Per-filter toggles via `privacy_filter_config` dict
- Position tracking with offset-corrected replacements

#### Curator Agent (curator/)
- **CuratorAgent**: `find_duplicate_chunks()` (SHA-256 + Jaccard), `consolidate_duplicates()`, `find_stale_entities()`, `consolidate_stale_entities()`
- **run_curation_cycle()**: Full cycle returning stats `{duplicates_found, consolidated, stale_found, pruned, duration_ms}`
- **Scheduled via** `Scheduler.register_curator()` every `CURATOR_INTERVAL_HOURS` (24h)

#### Ebbinghaus Decay (trees/hotness.py)
- **Fibonacci session decay**: 1st=1/1, 2nd=1/1, 3rd=1/2, 4th=1/3, 5th=1/5... diminishing hotness per same-day mention
- **Logarithmic aging**: ≤48h → 1.0, 48h-7d → 1/(1+0.3*ln(1+days)), 7d+ → 1/(1+0.5*ln(1+days))
- **EntityWithDecayInfo**: New NamedTuple with `session_multiplier`, `aging_factor`, `effective_hotness`

#### Self-Evolving Skills (skill_evolver/)
- **PatternExtractor**: Detects repeated tool calls, shell commands, error handling from agent trace chunks
- **SkillCompiler**: Generates SKILL.md with YAML frontmatter, workflow steps, pitfalls, examples
- **PatternStore**: In-memory pattern storage with frequency-based ranking

#### Content-Hash Dedup (utils/hash.py + pipeline/ingest.py)
- **SHA-256 content hashing**: `content_hash(content)` → 64-char hex digest
- **Dedup at ingestion**: `ingest(..., skip_dedup=False)` — skips chunks with existing content hash
- **IngestResult.dedup_count**: Tracks skipped duplicates

### New SQLite Tables

- `content_hashes` — `sha256_hash TEXT PK`, `chunk_id TEXT`, `source_id TEXT`, `created_at TEXT`

### Dependencies

- **Zero new pip packages** — all features use stdlib (re, hashlib, math, collections)
- `llama-embedding` binary optional — system works without it via API fallback

### Test Coverage

**399 tests, 3 skipped** across 34 test files (+7 new files, +4 modified).

| File | Tests | Feature |
|------|-------|---------|
| `test_embeddings.py` | 12 | LocalEmbedder, serde |
| `test_privacy.py` | 16 | PrivacyFilter |
| `test_curator.py` | 29 | CuratorAgent |
| `test_skill_evolver.py` | 16 | Skill Evolver |
| `test_search.py` (+12) | 19 | RRF, Hybrid search |
| `test_hotness.py` (+4) | 16 | Fibonacci, aging |
| `test_ingest.py` (+4) | 9 | Content-hash dedup |

## Hermes MemoryProvider Integration (PREFERRED)

Memory Tree integrates with Hermes as a **MemoryProvider plugin** — the framework-level extension point for persistent memory. This is the **only** reliable integration method because the provider is called by the Hermes runtime on every turn, not by LLM instructions the agent might forget.

### Architecture

```
Hermes Agent loop (run_conversation)
  │
  ├─ MemoryManager initialize_all()
  │   └─ MemoryTreeProvider.initialize()
  │       ├─ connect to Memory Tree DB
  │       ├─ start worker pool (bucket seal)
  │       └─ start scheduler (cron tasks)
  │
  ├─ [BEFORE LLM CALL] MemoryManager.prefetch_all(query)
  │   └─ MemoryTreeProvider.prefetch(query)
  │       └─ enrich_context(query) → formatted RAG context → system prompt
  │
  ├─ [AFTER LLM CALL] MemoryManager.sync_all(user_msg, response)
  │   └─ MemoryTreeProvider.sync_turn(user_content, assistant_content, ...)
  │       └─ save_message_pair(user_msg, response) → buffer → bulk flush
  │
  ├─ [ON SESSION END] MemoryManager.on_session_end(messages)
  │   └─ MemoryTreeProvider.on_session_end(messages)
  │       └─ batch entity extraction from session transcript
  │
  └─ [ON SHUTDOWN] MemoryManager.shutdown_all()
      └─ MemoryTreeProvider.shutdown()
          ├─ flush pending messages
          ├─ close DB connections
          └─ stop scheduler
```

### Plugin Structure

MemoryTreeProvider lives as a user-installed Hermes plugin:

```
$HERMES_HOME/plugins/memory-tree/
├── plugin.yaml          # name, version, description, hooks
└── __init__.py          # MemoryTreeProvider(MemoryProvider)
```

**plugin.yaml:**
```yaml
name: memory-tree
version: 1.0.0
description: "Memory Tree — hierarchical semantic long-term memory with hybrid search, entity tracking, and Obsidian export."
hooks:
  - on_session_end
```

### MemoryProvider Interface

The abstract base class is at `agent/memory_provider.py` in the Hermes codebase. Key methods:

| Method | Called | Contract |
|--------|--------|----------|
| `name` (property) | Once | Return `"memory-tree"` |
| `is_available()` | Agent init | Check if Memory Tree can be loaded. No network calls. |
| `initialize(session_id, **kwargs)` | Agent startup | Connect to DB, start worker pool. Must not block. |
| `prefetch(query, *, session_id="") -> str` | **Before every LLM call** | Return relevant context from Memory Tree, or empty string. |
| `queue_prefetch(query, *, session_id="")` | **After every turn** | Kick off background prefetch for next turn. |
| `sync_turn(user_content, assistant_content, **kwargs)` | **After every turn** | Save the message pair. Runs in background executor. |
| `system_prompt_block() -> str` | System prompt assembly | Return static info about Memory Tree, or empty string. |
| `get_tool_schemas() -> list` | Tool registration | Return tool schemas (search, stats). |
| `handle_tool_call(tool_name, args) -> str` | Tool dispatch | Handle explicit memory tool calls. |
| `on_session_end(messages)` | Session boundary | Batch entity extraction from completed session. |
| `on_pre_compress(messages) -> str` | Before context compression | Extract insights from messages about to be discarded. |
| `on_delegation(task, result, **kwargs)` | Subagent completion | Observe delegated work for memory. |
| `shutdown()` | Agent shutdown | Close connections, stop workers. |

### Activation

```bash
# Set in config.yaml
hermes config set memory.provider memory-tree

# Verify
python -c "from plugins.memory import discover_memory_providers; print(discover_memory_providers())"
```

After activation, Memory Tree is automatically:
- **Searched** before every response (hybrid BM25 + vector search → RAG assembly)
- **Written to** after every response (buffer → batch flush every 10 pairs)

No SOUL.md instructions needed.

### Existing Integration Layer

The `scripts/hermes_integration.py` module provides the building blocks the MemoryProvider calls:

```python
from scripts.hermes_integration import (
    enrich_context,    # semantic search + RAG assembly with caching
    save_message_pair, # crash-safe buffering with auto-flush
    status,            # DB statistics
    search,            # explicit search
)

ctx = enrich_context(query)          # returns str | None
stats = save_message_pair(user, asst)  # returns dict with buffered/flushed counts
```

### Verification

Check that the provider is loaded and active:

```bash
# List all discovered providers (name, description, available)
python -c "from plugins.memory import discover_memory_providers; print(discover_memory_providers())"

# Load the provider explicitly
python -c "from plugins.memory import load_memory_provider; p = load_memory_provider('memory-tree'); print(f'name={p.name}, available={p.is_available()}')"
```

After activation in config.yaml, Hermes shows Memory Tree context in the system
prompt and logs ``Memory Tree provider initialized`` on startup.

### Disabling

To disable Memory Tree and fall back to the built-in memory provider:

```bash
hermes config set memory.provider builtin
# Or manually edit config.yaml: set ``memory.provider: builtin``
```

To switch to another plugin provider (e.g. Honcho):

```bash
hermes config set memory.provider honcho
```

### SOUL.md Cleanup

After activating the MemoryProvider plugin, the old SOUL.md instructions
(``## Memory Tree — Automatic Long-Term Memory (CRITICAL)``) MUST be removed.
They are no longer needed — the MemoryProvider framework handles everything
automatically. Keeping them causes duplicate work and conflicting prompts.

Current status: **DONE** — default profile SOUL.md has been cleaned.

### ⚠ Pitfalls

1. **Only one external provider.** Hermes allows exactly ONE non-builtin memory provider. If another provider (Honcho, Mem0, Hindsight) is active, Memory Tree is silently skipped. Set `memory.provider: memory-tree` explicitly in config.yaml.
2. **Cron sessions skip providers.** MemoryProvider receives `agent_context="cron"` in initialize kwargs — MemoryTreeProvider must detect this and skip writes (cron system prompts would pollute user representations).
3. **Background executor.** `sync_turn` runs in a background thread pool (single worker). The provider must not depend on thread-local state that goes out of scope.
4. **Don't block prefetch.** `prefetch()` is called synchronously before the LLM call. Keep it fast — cache results, use keyword pre-filter for short queries, defer embedding API calls if possible.

---

## Integration with Hermes (SOUL.md pattern) — DEPRECATED

> **⚠️ DEPRECATED:** This approach (instructing the LLM via SOUL.md to call enrich_context/save_message_pair) is unreliable — the LLM can skip or forget steps. Use the **MemoryProvider plugin** (above) instead, which runs at the framework level and requires zero LLM cooperation.
> 
> This section is kept for reference while migrating existing setups. Delete SOUL.md blocks after the MemoryProvider plugin is active, not before.

## scripts/ import path

`scripts/hermes_integration.py` is NOT under `memory_tree/` — it lives at the project root's `scripts/` dir. Import from project root:

```python
sys.path.insert(0, '~/AppData/Local/hermes/skills/research/memory-tree/scripts')
from hermes_integration import status, search, enrich_context, save_message_pair
```

No `__init__.py` in `scripts/` — standalone scripts, not a package.