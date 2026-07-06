# Memory Tree Test Conventions

## Fixture Template

Every test file that hits the DB uses this exact fixture:

```python
import sqlite3
import pytest
from memory_tree.db import init_db

@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()
```

The `PRAGMA journal_mode=WAL` is best-effort — `init_db()` already catches `OperationalError` for in-memory DBs.

## Insertion Helpers (copy-paste template)

```python
def _insert_source(conn, source_id="source::test"):
    conn.execute(
        """INSERT OR IGNORE INTO sources
           (source_id, source_type, title, ingested_at)
           VALUES (?, 'test', 'Test Source', datetime('now'))""",
        (source_id,),
    )
    conn.commit()

def _insert_chunk(conn, chunk_id, source_id="source::test",
                  content="Some meaningful content here.", seq_index=0,
                  created_at=None):
    """Use plain INSERT (not INSERT OR IGNORE) to avoid FTS5 sync corruption."""
    if created_at:
        conn.execute(
            """INSERT INTO chunks
               (chunk_id, source_id, seq_index, content, canonicalized,
                token_count, score_fast, language, created_at)
               VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', ?)""",
            (chunk_id, source_id, seq_index, content, content, created_at),
        )
    else:
        conn.execute(
            """INSERT INTO chunks
               (chunk_id, source_id, seq_index, content, canonicalized,
                token_count, score_fast, language, created_at)
               VALUES (?, ?, ?, ?, ?, 10, 0.5, 'en', datetime('now'))""",
            (chunk_id, source_id, seq_index, content, content),
        )
    conn.commit()

def _insert_leaf(conn, chunk_id, state="pending_extraction"):
    leaf_id = f"leaf::{chunk_id}"
    conn.execute(
        """INSERT OR IGNORE INTO leaves
           (leaf_id, chunk_id, state, created_at, updated_at)
           VALUES (?, ?, ?, datetime('now'), datetime('now'))""",
        (leaf_id, chunk_id, state),
    )
    conn.commit()

def _insert_entity(conn, name, hotness=1.0):
    conn.execute(
        """INSERT OR REPLACE INTO entities
           (entity_name, entity_type, hotness_score, mention_count, level)
           VALUES (?, 'topic', ?, 1, 1)""",
        (name, hotness),
    )
    conn.commit()
```

## Job Helper

```python
import json
from memory_tree.queue.job import Job

def _make_job(payload_dict, job_id=1):
    return Job(
        job_id=job_id,
        kind="digest_daily",  # or whatever kind the handler expects
        payload=json.dumps(payload_dict),
    )
```

## LLM Mocking Patterns

### Pattern A: Patch in the importing module

```python
with patch("memory_tree.pipeline.digester.call_llm", return_value=None):
    result = digester.generate_digest("2026-04-10")
```

### Pattern B: Mock the Sealer

```python
from unittest.mock import MagicMock
from memory_tree.lifecycle.sealer import Sealer, SealResult

mock_sealer = MagicMock(spec=Sealer)
mock_sealer.summarize.return_value = SealResult(
    summary="Mocked summary.", token_count=25, method="llm",
)
digester = Digester(db_conn, sealer=mock_sealer)
```

### Pattern C: Mock a Digester for handler tests

```python
mock_digester = MagicMock(spec=Digester)
mock_digester.generate_digest.return_value = DigestResult(
    date="2026-06-01", summary="Mocked daily summary.",
    entity_count=3, top_entities=[{"name": "Test", "hotness": 1.0}],
    emotional_tone="neutral",
)
result = handle_digest_daily(job, db_conn, mock_digester)
```

## FTS5 Workaround (Windows in-memory SQLite)

When testing `_prune_old_chunks` or `handle_flush_stale` with old chunks on in-memory DB, the FTS5 content-sync table corrupts with `sqlite3.DatabaseError` on the subquery DELETE. **Drop the FTS table before the prune call:**

```python
db_conn.execute("DROP TABLE IF EXISTS chunks_fts")
db_conn.commit()
count = _prune_old_chunks(db_conn)
```

This is safe because `_prune_old_chunks` already wraps the FTS DELETE in `try/except OperationalError` — missing the table is handled gracefully.

## Global Tree Setup

```python
def _setup_global_node(conn, date, chunk_ids, is_sealed=0):
    nid = f"global::{date}"
    conn.execute(
        """INSERT OR REPLACE INTO global_tree
           (node_id, date, level, chunk_ids, token_count, is_sealed, created_at)
           VALUES (?, ?, 0, ?, 100, ?, datetime('now'))""",
        (nid, date, json.dumps(chunk_ids), is_sealed),
    )
    conn.commit()
```

## Bucket Setup

```python
def _insert_bucket(conn, bucket_id, tree_kind="source", tree_key="test",
                   level=0, seq=0, is_sealed=0, created_at_delta=0):
    if created_at_delta >= 0:
        created_at = "datetime('now')"
    else:
        created_at = f"datetime('now', '{created_at_delta} seconds')"
    conn.execute(
        f"""INSERT OR IGNORE INTO buckets
           (bucket_id, tree_kind, tree_key, level, seq,
            leaf_count, is_sealed, created_at)
           VALUES (?, ?, ?, ?, ?, 1, ?, {created_at})""",
        (bucket_id, tree_kind, tree_key, level, seq, is_sealed),
    )
    conn.commit()
```

## Scheduler Testing

- Use `MagicMock` callables to verify task execution
- Short intervals (0.01s) with `time.sleep(0.05)` + `assert call_count >= 1`
- Always call `.stop()` in tests to clean up timer threads
- APScheduler may be available in the test env — `Scheduler._use_apscheduler` will be `True`
