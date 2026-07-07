import os

# --- Paths ---
HERMES_HOME = os.environ.get('HERMES_HOME', os.path.expanduser('~/.hermes'))
MEMORY_TREE_DB = os.path.join(HERMES_HOME, 'memory_tree', 'chunks.db')

# --- Chunking ---
CHUNK_MAX_TOKENS=3000
CHUNK_MIN_TOKENS = 50
CHUNK_ID_HASH_LEN = 16

# --- Scoring ---
SCORE_RECENCY_HALF_LIFE = 48
SCORE_USER_MULTIPLIER = 1.3
SCORE_INTERACTIVE_BOOST = 0.2
SCORE_MIN_LENGTH = 50
SCORE_ADMISSION_THRESHOLD = 0.3

# --- Queue ---
QUEUE_POLL_INTERVAL = 5.0          # секунд
QUEUE_MAX_RETRIES = 3

# --- Buffer / Seal (Phase 2) ---
BUFFER_SEAL_THRESHOLD = 10         # chunks до seal
BUFFER_MAX_AGE_SECONDS = 3600      # 1 час stale-flush
SEAL_INTERVAL_SECONDS = 60         # мин между seal на одно дерево
MAX_DEPTH = 2                      # L0 + L1 + L2

# --- LLM Seal ---
SEAL_PRIMARY_MODEL = "openrouter/qwen/qwen-2.5-32b-instruct"
SEAL_FALLBACK_CHARS = 500          # fallback truncation
SEAL_MAX_SUMMARY_WORDS = 200
SEAL_LLM_SEMAPHORE = 2             # макс параллельных LLM вызовов

# --- Worker Pool ---
WORKER_COUNT = 3

# --- Entity Extraction (Phase 3) ---
ENTITY_EXTRACTION_MODEL = "openrouter/qwen/qwen-2.5-7b-instruct"
ENTITY_BATCH_SIZE = 5
ENTITY_CACHE_TTL = 86400

# --- Hotness / Topic Trees (Phase 3) ---
HOTNESS_HALF_LIFE_HOURS = 24
HOTNESS_THRESHOLD = 2.0
HOTNESS_WARM_THRESHOLD = 0.5
HOTNESS_MAX_ENTITIES = 20
HOTNESS_PRUNE_THRESHOLD = 0.01
HOTNESS_RECENCY_HOURS = 48
HOTNESS_AGING_WEEK_FACTOR = 0.3
HOTNESS_AGING_MONTH_FACTOR = 0.5

# --- Global / Digest (Phase 4) ---
GLOBAL_SEAL_HOUR = 0             # midnight UTC
GLOBAL_DIGEST_HOUR = 3           # 3 AM UTC
DIGEST_MAX_WORDS = 300
DIGEST_MODEL = "openrouter/qwen/qwen-2.5-72b-instruct"

# --- Retention (Phase 4) ---
CHUNK_RETENTION_DAYS = 90
NODE_RETENTION_DAYS = 365
DIGEST_RETENTION_DAYS = 730      # 2 years

# --- Digest Buffer (Phase 4) ---
DIGEST_BUFFER_SEAL_THRESHOLD = 15  # chunks before auto-seal

# --- Obsidian Vault (Phase 5) ---
OBSIDIAN_VAULT_PATH = os.path.join(
    os.path.expanduser("~"),
    "Documents", "Obsidian Vault", "Projects", "Hermes Agent", "memory-tree"
)

# --- Curator (Phase 7) ---
CURATOR_INTERVAL_HOURS = 24
