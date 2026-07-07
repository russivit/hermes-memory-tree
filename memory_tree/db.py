import sqlite3
from typing import Any

from memory_tree.config import MEMORY_TREE_DB


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a connection to the SQLite database and enable WAL mode.

    Uses *MEMORY_TREE_DB* from :mod:`memory_tree.config` when *db_path*
    is ``None``.
    """
    path = db_path or MEMORY_TREE_DB
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass  # in-memory DB or locked; WAL not supported — use DELETE (default)
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create all tables, indexes, and the FTS5 virtual table if they do not
    already exist."""
    schema = """
    CREATE TABLE IF NOT EXISTS sources (
        source_id       TEXT PRIMARY KEY,
        source_type     TEXT NOT NULL,
        title           TEXT,
        uri             TEXT,
        checksum        TEXT,
        byte_size       INTEGER,
        token_count     INTEGER,
        metadata        TEXT DEFAULT '{}',
        ingested_at     TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id        TEXT PRIMARY KEY,
        source_id       TEXT NOT NULL REFERENCES sources(source_id),
        seq_index       INTEGER NOT NULL,
        content         TEXT NOT NULL,
        canonicalized   TEXT NOT NULL,
        token_count     INTEGER NOT NULL,
        score_fast      REAL NOT NULL DEFAULT 0.0,
        score_deep      REAL,
        language        TEXT DEFAULT 'unknown',
        created_at      TEXT NOT NULL DEFAULT (datetime('now')),
        UNIQUE(source_id, seq_index)
    );

    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        content, canonicalized,
        content=chunks, content_rowid=rowid,
        tokenize='unicode61'
    );

    CREATE TABLE IF NOT EXISTS leaves (
        leaf_id         TEXT PRIMARY KEY,
        chunk_id        TEXT NOT NULL REFERENCES chunks(chunk_id),
        state           TEXT NOT NULL DEFAULT 'pending_extraction'
                        CHECK(state IN ('pending_extraction','admitted','buffering','sealed','dropped')),
        bucket_id       TEXT,
        entity_ids      TEXT DEFAULT '[]',
        hotness         REAL DEFAULT 0.0,
        created_at      TEXT NOT NULL DEFAULT (datetime('now')),
        updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS mem_tree_jobs (
        job_id          INTEGER PRIMARY KEY AUTOINCREMENT,
        kind            TEXT NOT NULL,
        dedupe_key      TEXT UNIQUE,
        payload         TEXT NOT NULL DEFAULT '{}',
        status          TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending','claimed','done','failed','cancelled')),
        priority        INTEGER DEFAULT 0,
        max_retries     INTEGER DEFAULT 3,
        retry_count     INTEGER DEFAULT 0,
        lease_until     TEXT,
        last_error      TEXT,
        created_at      TEXT NOT NULL DEFAULT (datetime('now')),
        claimed_at      TEXT,
        done_at         TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_leaves_state ON leaves(state);
    CREATE INDEX IF NOT EXISTS idx_leaves_bucket ON leaves(bucket_id);
    CREATE INDEX IF NOT EXISTS idx_jobs_status ON mem_tree_jobs(status, priority DESC);
    CREATE INDEX IF NOT EXISTS idx_jobs_kind ON mem_tree_jobs(kind);
    CREATE INDEX IF NOT EXISTS idx_jobs_lease ON mem_tree_jobs(lease_until);

    CREATE TABLE IF NOT EXISTS buckets (
        bucket_id       TEXT PRIMARY KEY,
        tree_kind       TEXT NOT NULL CHECK(tree_kind IN ('source','topic','global')),
        tree_key        TEXT NOT NULL,
        level           INTEGER NOT NULL DEFAULT 0,
        seq             INTEGER NOT NULL,
        summary_text    TEXT,
        summary_tokens  INTEGER,
        parent_bucket   TEXT REFERENCES buckets(bucket_id),
        leaf_count      INTEGER DEFAULT 0,
        is_sealed       INTEGER NOT NULL DEFAULT 0,
        sealed_at       TEXT,
        created_at      TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS source_trees (
        tree_id         TEXT PRIMARY KEY,
        source_id       TEXT NOT NULL REFERENCES sources(source_id),
        root_bucket     TEXT REFERENCES buckets(bucket_id),
        leaf_count      INTEGER DEFAULT 0,
        depth           INTEGER DEFAULT 0,
        last_sealed_at  TEXT,
        created_at      TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE INDEX IF NOT EXISTS idx_buckets_tree ON buckets(tree_kind, tree_key, level);
    CREATE INDEX IF NOT EXISTS idx_buckets_parent ON buckets(parent_bucket);

    -- Phase 6: Embeddings for semantic search
    CREATE TABLE IF NOT EXISTS chunk_embeddings (
        chunk_id      TEXT PRIMARY KEY REFERENCES chunks(chunk_id),
        embedding     BLOB NOT NULL,
        model         TEXT NOT NULL DEFAULT 'nomic-embed-text-v1.5',
        dimensions    INTEGER NOT NULL DEFAULT 768,
        created_at    TEXT NOT NULL DEFAULT (datetime('now'))
    );

    -- Phase 7: Content-hash deduplication at ingestion level
    CREATE TABLE IF NOT EXISTS content_hashes (
        sha256_hash   TEXT PRIMARY KEY,
        chunk_id      TEXT NOT NULL REFERENCES chunks(chunk_id),
        source_id     TEXT NOT NULL,
        created_at    TEXT NOT NULL DEFAULT (datetime('now'))
    );

    -- Phase 3: Entity Extraction + Topic Trees
    CREATE TABLE IF NOT EXISTS entities (
        entity_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        entity_name     TEXT NOT NULL UNIQUE,
        entity_type     TEXT NOT NULL DEFAULT 'unknown'
                        CHECK(entity_type IN ('person','project','topic','concept','place','unknown')),
        hotness_score   REAL NOT NULL DEFAULT 0.0,
        mention_count   INTEGER NOT NULL DEFAULT 0,
        last_mentioned  TEXT,
        first_seen      TEXT NOT NULL DEFAULT (datetime('now')),
        level           INTEGER NOT NULL DEFAULT 0
                        CHECK(level IN (0, 1, 2)),
        is_topic_built  INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS chunk_entities (
        chunk_id    TEXT NOT NULL REFERENCES chunks(chunk_id),
        entity_id   INTEGER NOT NULL REFERENCES entities(entity_id),
        confidence  REAL NOT NULL DEFAULT 0.5,
        extracted_at TEXT NOT NULL DEFAULT (datetime('now')),
        PRIMARY KEY (chunk_id, entity_id)
    );

    CREATE TABLE IF NOT EXISTS topic_trees (
        tree_id         TEXT PRIMARY KEY,
        entity_name     TEXT NOT NULL,
        root_bucket     TEXT REFERENCES buckets(bucket_id),
        hotness         REAL DEFAULT 0.0,
        leaf_count      INTEGER DEFAULT 0,
        depth           INTEGER DEFAULT 0,
        last_updated    TEXT,
        created_at      TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE INDEX IF NOT EXISTS idx_entities_hotness ON entities(hotness_score DESC);
    CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);

    -- Phase 5: Provenance tracking
    CREATE TABLE IF NOT EXISTS provenance (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        chunk_id      TEXT NOT NULL REFERENCES chunks(chunk_id),
        source_id     TEXT NOT NULL REFERENCES sources(source_id),
        operation     TEXT NOT NULL,
        parent_id     TEXT,
        details       TEXT DEFAULT '{}',
        created_at    TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS provenance_edges (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        from_node       TEXT NOT NULL,
        to_node         TEXT NOT NULL,
        relationship    TEXT NOT NULL CHECK(relationship IN ('contains','summarizes','derives_from','references')),
        weight          REAL DEFAULT 1.0,
        created_at      TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE INDEX IF NOT EXISTS idx_provenance_chunk ON provenance(chunk_id);
    CREATE INDEX IF NOT EXISTS idx_provenance_source ON provenance(source_id);
    CREATE INDEX IF NOT EXISTS idx_provenance_edges_from ON provenance_edges(from_node);
    CREATE INDEX IF NOT EXISTS idx_provenance_edges_to ON provenance_edges(to_node);
    """
    conn.executescript(schema)

    # Phase 2 migration: add bucket_seq column to leaves if missing
    try:
        conn.execute("ALTER TABLE leaves ADD COLUMN bucket_seq INTEGER DEFAULT NULL")
    except sqlite3.OperationalError:
        pass  # column already exists

    # Phase 5 migration: rebuild FTS with unicode61 tokenizer for Russian support.
    # Only runs if FTS was created with old porter tokenizer (detected by checking
    # if chunks_fts_config has a 'version' row but no 'tokenize' key).
    try:
        has_version = conn.execute(
            "SELECT COUNT(*) as c FROM chunks_fts_config WHERE key='version'"
        ).fetchone()
        if has_version and has_version['c'] > 0:
            has_tokenize = conn.execute(
                "SELECT COUNT(*) as c FROM chunks_fts_config WHERE key='tokenize'"
            ).fetchone()
            if not has_tokenize or has_tokenize['c'] == 0:
                # New-style FTS5 v4 with unicode61 -- skip
                pass
            else:
                # Old-style porter -- need migration
                conn.executescript("""
                    DROP TABLE IF EXISTS chunks_fts;
                    DROP TABLE IF EXISTS chunks_fts_config;
                    DROP TABLE IF EXISTS chunks_fts_data;
                    DROP TABLE IF EXISTS chunks_fts_docsize;
                    DROP TABLE IF EXISTS chunks_fts_idx;
                """)
                conn.execute("""
                    CREATE VIRTUAL TABLE chunks_fts USING fts5(
                        content, canonicalized,
                        content=chunks, content_rowid=rowid,
                        tokenize='unicode61'
                    )
                """)
                conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    except sqlite3.OperationalError:
        pass  # table doesn't exist yet -- first init

    # Phase 4: Global Tree + Daily Digests
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS global_tree (
        node_id       TEXT PRIMARY KEY,
        date          TEXT NOT NULL UNIQUE,
        level         INTEGER NOT NULL DEFAULT 0,
        parent_id     TEXT REFERENCES global_tree(node_id),
        summary       TEXT,
        chunk_ids     TEXT DEFAULT '[]',
        token_count   INTEGER DEFAULT 0,
        digest_text   TEXT,
        is_sealed     INTEGER NOT NULL DEFAULT 0,
        sealed_at     TEXT,
        created_at    TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS daily_digests (
        date          TEXT PRIMARY KEY,
        summary       TEXT NOT NULL,
        node_count    INTEGER DEFAULT 0,
        entity_count  INTEGER DEFAULT 0,
        top_entities  TEXT DEFAULT '[]',
        emotional_tone TEXT,
        generated_at  TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE INDEX IF NOT EXISTS idx_global_tree_date ON global_tree(date);
    CREATE INDEX IF NOT EXISTS idx_global_tree_parent ON global_tree(parent_id);
    """)


def get_or_create_source(
    conn: sqlite3.Connection,
    source_id: str,
    source_type: str,
    title: str | None = None,
    uri: str | None = None,
    checksum: str | None = None,
    byte_size: int | None = None,
    token_count: int | None = None,
    metadata: str | None = None,
) -> dict[str, Any]:
    """Insert a new source row if one does not already exist for
    *source_id*, then return the current row as a plain dictionary."""
    conn.execute(
        """
        INSERT OR IGNORE INTO sources
            (source_id, source_type, title, uri, checksum, byte_size,
             token_count, metadata)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_id,
            source_type,
            title,
            uri,
            checksum,
            byte_size,
            token_count,
            metadata or "{}",
        ),
    )

    row = conn.execute(
        "SELECT * FROM sources WHERE source_id = ?", (source_id,)
    ).fetchone()

    return dict(row)
