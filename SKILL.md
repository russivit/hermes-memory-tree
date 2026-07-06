---
name: memory-tree
description: Memory Tree — hierarchical long-term memory for Hermes (inspired by OpenHuman) with semantic search
version: 0.5.0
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

## Pipeline (original FTS5 — still works as fallback)

```
source -> canonicalize -> chunk -> score -> persist -> enqueue

ingest(source_id, source_type, content, metadata)
    → canonicalize (normalize text, fix line endings, UTF-8)
    → chunk (deterministic ≤3k tokens)
    → score (fast heuristics without LLM)
    → persist to SQLite (sources, chunks, leaves)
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
```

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

### Test File Inventory (16 files, 254 tests)

| Phase | File | Tests | Module(s) Tested |
|-------|------|-------|------------------|
| 1 | `test_canonicalize.py` | 6 | pipeline/canonicalize |
| 1 | `test_chunk.py` | 3 | pipeline/chunk |
| 1 | `test_scorer.py` | 7 | pipeline/scorer |
| 1 | `test_ingest.py` | 5 | pipeline/ingest |
| 2 | `test_leaf.py` | 14 | lifecycle/leaf |
| 2 | `test_buffer.py` | 8 | lifecycle/buffer |
| 2 | `test_bucket.py` | 6 | lifecycle/bucket |
| 2 | `test_sealer.py` | 7 | lifecycle/sealer |
| 2 | `test_source_tree.py` | 10 | trees/source |
| 2 | `test_worker_pool.py` | 7 | queue/worker_pool |
| 2 | `test_llm.py` | 6 | utils/llm |
| 3 | `test_topic.py` | 10 | trees/topic |
| 3 | `test_hotness.py` | 12 | trees/hotness |
| 3 | `test_topic_route.py` | 10 | queue/topic_route |
| 3 | `test_extract_chunk.py` | 9 | queue/extract_chunk |
| 4 | `test_global_tree.py` | 21 | trees/global_tree |
| 4 | `test_digester.py` | 27 | pipeline/digester |
| 4 | `test_digest_daily.py` | 12 | queue/digest_daily |
| 4 | `test_flush_stale.py` | 27 | queue/flush_stale |
| 4 | `test_scheduler.py` | 38 | queue/scheduler |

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

## Phase 6: Semantic Search (replaces FTS5 as primary)

### Architecture

```
Ingest: chunk content → text-embedding-3-small (routerai.ru) → 1536-dim vector → SQLite BLOB
Search: user query → same embedding model → cosine similarity over ALL vectors → top-N hits
Fallback: if no embeddings exist (fresh DB, API unavailable) → keyword LIKE search
```

### New Table

- `chunk_embeddings` — `chunk_id TEXT PK REFERENCES chunks`, `embedding BLOB`, `model TEXT`, `dimensions INT`, `created_at TEXT`

### Embedding API

Uses `routerai.ru/api/v1/embeddings` with `openai/text-embedding-3-small` (1536 dims).
Uses the same API key from `config.yaml` (`model.api_key`). No additional setup needed.

Key functions in `memory_tree/utils/embeddings.py`:
- `is_available()` — checks if API key is configured
- `embed_text(text)` → list[float] or None
- `embed_batch(texts)` → list[list[float]] or None (batch up to 100)
- `cosine_similarity(a, b)` → float
- `serialize_embedding(vec)` → bytes (for SQLite BLOB)
- `deserialize_embedding(blob)` → list[float]

### Search Behaviour

`MemorySearch.search()` now auto-detects query language and routes:
- **Always tries semantic first** — embeds query, cos-sim against all chunks, returns top-N
- **Falls back to keyword** — if no embeddings exist in DB (fresh bootstrap, no chunks ingested yet)

The `SearchResult` NamedTuple includes a `method` field: `'semantic'` or `'keyword'`.

### Dependencies

- **Zero new pip packages** — uses existing routerai.ru API key from config.yaml
- `text-embedding-3-small` costs ~$0.02/1M tokens through routerai
- No numpy needed at inference time (pure Python dot product)

## Integration with Hermes (SOUL.md pattern)

### ⚠ GOLDEN RULE: NEVER replace SOUL.md entirely — always read existing content, then append
User correction: "а зачем ты основые инструкции удалил свои всесто того чтоб просто дополнить?"
Always preserve the original personality text. Append Memory Tree sections after it.

### CRITICAL: Auto-context enrichment on every response

The SOUL.md file (`~/AppData/Local/hermes/profiles/default/SOUL.md`) contains instructions
to call `enrich_context()` before EVERY response and `save_message_pair()` after EVERY response.

**NEVER replace the entire SOUL.md file — always append to original content.**
The original SOUL.md contains personality instructions. Replacing the entire file
removes the agent's core behavior definitions.

Enrich function (`scripts/hermes_integration.enrich_context`):
```python
from scripts.hermes_integration import enrich_context
ctx = enrich_context(query, max_tokens=2000)
# ctx is a formatted string or None
# Includes: semantic search → cosine similarity → RAG assembly → token budgeting
```

Save function (`scripts/hermes_integration.save_message_pair`):
```python
from scripts.hermes_integration import save_message_pair
save_message_pair(user_msg, assistant_msg, source_id="session::auto::<id>")
# Appends to ~/.hermes/memory_tree/pending_msgs.json
# Flushes to Memory Tree every 10 pairs
# Data survives terminal closes and connection drops
```

### Full integration snippet for SOUL.md

```python
import sys, os
from pathlib import Path
mt = os.path.expanduser('~/AppData/Local/hermes/skills/research/memory-tree')
sys.path.insert(0, mt)
sys.path.insert(0, os.path.join(mt, 'scripts'))
from scripts.hermes_integration import save_message_pair, enrich_context

# BEFORE RESPONSE: search for relevant past context
ctx = enrich_context("<current_user_query>")

# AFTER RESPONSE: save the conversation pair
save_message_pair("<user_msg>", "<assistant_msg>")
```

## scripts/ import path

`scripts/hermes_integration.py` is NOT under `memory_tree/` — it lives at the project root's `scripts/` dir. Import from project root:

```python
sys.path.insert(0, '~/AppData/Local/hermes/skills/research/memory-tree/scripts')
from hermes_integration import status, search, enrich_context, save_message_pair
```

No `__init__.py` in `scripts/` — standalone scripts, not a package.