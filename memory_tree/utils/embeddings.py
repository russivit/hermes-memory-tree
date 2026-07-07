"""Embedding generation for Memory Tree semantic search.

Gets embeddings via OpenRouter API. Falls back to identity (no-op)
if no API key is available — keyword search remains as fallback.
"""

from __future__ import annotations

import os
import json
import urllib.request
import urllib.parse
from typing import Sequence
from pathlib import Path
import re


EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIMS = 1536
EMBEDDING_BASE_URL = "https://routerai.ru/api/v1"

# Cache the API key check
_has_api_key: bool | None = None


def _get_any_key() -> str | None:
    """Try to find an API key from any available source."""
    global _has_api_key
    if _has_api_key is False:
        return None

    # 1. Check env vars
    for env_var in ["OPENROUTER_API_KEY", "OPENAI_API_KEY"]:
        val = os.environ.get(env_var)
        if val and "***" not in val and len(val) > 10:
            _has_api_key = True
            return val

    # 2. Check Hermes config.yaml for model.api_key
    for config_candidate in [
        os.path.join(os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes")), "config.yaml"),
        os.path.expanduser("~/AppData/Local/hermes/config.yaml"),
    ]:
        if os.path.exists(config_candidate):
            with open(config_candidate, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    # Look for: api_key: sk-...
                    if line.startswith("api_key:"):
                        key = line.split(":", 1)[1].strip().strip("\"'")
                        if key and "***" not in key and len(key) > 10:
                            _has_api_key = True
                            return key

    # 3. Check .env files (last resort, keys might be redacted)
    key = _check_env_file()
    if key:
        _has_api_key = True
        return key

    _has_api_key = False
    return None


def _check_env_file() -> str | None:
    """Read .env files, skipping redacted lines."""
    for env_path in [
        Path.home() / ".hermes/.env",
        Path.home() / "AppData/Local/hermes/.env",
    ]:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("OPENROUTER_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("\"'")
                    if key and "***" not in key and len(key) > 10:
                        return key
                elif line.startswith("OPENAI_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("\"'")
                    if key and "***" not in key and len(key) > 10:
                        return key
    return None


def is_available() -> bool:
    """Check if embedding API is configured."""
    return _get_any_key() is not None


def embed_text(text: str) -> list[float] | None:
    """Get embedding vector for a text string.

    Args:
        text: Text to embed (up to ~8000 tokens).

    Returns:
        List of floats (embedding vector), or None if unavailable.
    """
    key = _get_any_key()
    if not key:
        return None

    # Truncate very long text to avoid token limits
    if len(text) > 12000:
        text = text[:12000]

    payload = json.dumps({
        "model": EMBEDDING_MODEL,
        "input": text,
    }).encode()

    req = urllib.request.Request(
        f"{EMBEDDING_BASE_URL}/embeddings",
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            return data["data"][0]["embedding"]
    except Exception:
        return None


def embed_batch(texts: Sequence[str]) -> list[list[float]] | None:
    """Get embeddings for multiple texts in one API call.

    Args:
        texts: Up to 100 texts to embed.

    Returns:
        List of embedding vectors, or None if unavailable.
    """
    key = _get_any_key()
    if not key or not texts:
        return None

    # Truncate
    truncated = [t[:12000] for t in texts]

    payload = json.dumps({
        "model": EMBEDDING_MODEL,
        "input": truncated,
    }).encode()

    req = urllib.request.Request(
        f"{EMBEDDING_BASE_URL}/embeddings",
        data=payload,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode())
            # Sort by index to preserve order
            sorted_data = sorted(data["data"], key=lambda x: x["index"])
            return [d["embedding"] for d in sorted_data]
    except Exception:
        return None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = 0.0
    na = 0.0
    nb = 0.0
    for ai, bi in zip(a, b):
        dot += ai * bi
        na += ai * ai
        nb += bi * bi
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / ((na ** 0.5) * (nb ** 0.5))


def serialize_embedding(vec: list[float]) -> bytes:
    """Serialize embedding vector to bytes for SQLite BLOB storage."""
    import struct
    return struct.pack(f"{len(vec)}f", *vec)


def deserialize_embedding(blob: bytes) -> list[float]:
    """Deserialize embedding vector from SQLite BLOB."""
    import struct
    return list(struct.unpack(f"{len(blob) // 4}f", blob))


# ── In-memory cache for search ──────────────────────────────────────────

_query_cache: dict[str, list[float]] = {}

def embed_query(text: str) -> list[float] | None:
    """Get embedding for a search query (cached in memory)."""
    if text in _query_cache:
        return _query_cache[text]
    vec = embed_text(text)
    if vec is not None:
        _query_cache[text] = vec
    return vec


# ── Local embedder via llama.cpp (offline, optional) ────────────────────

class LocalEmbedder:
    """Embedding via local llama.cpp ``llama-embedding`` CLI.

    Looks for the ``llama-embedding`` binary in common locations and
    a ``.gguf`` embedding model file.  Gracefully degrades (returns
    ``is_available() == False``) when either is missing.

    Embedding dimension: 768 (nomic-embed-text-v1.5).
    """

    _BINARY_CANDIDATES = [
        "llama-embedding",
        "./llama.cpp/build/bin/llama-embedding",
        "./llama.cpp/llama-embedding",
        os.path.expanduser("~/llama.cpp/build/bin/llama-embedding"),
        os.path.expanduser("~/llama.cpp/llama-embedding"),
        "/usr/local/bin/llama-embedding",
    ]

    _MODEL_CANDIDATES = [
        "nomic-embed-text-v1.5.f16.gguf",
        "./nomic-embed-text-v1.5.f16.gguf",
        "./models/nomic-embed-text-v1.5.f16.gguf",
        os.path.expanduser("~/llama.cpp/models/nomic-embed-text-v1.5.f16.gguf"),
        os.path.expanduser("~/llama.cpp/nomic-embed-text-v1.5.f16.gguf"),
        "/usr/local/share/llama.cpp/models/nomic-embed-text-v1.5.f16.gguf",
    ]

    def __init__(self) -> None:
        self._binary: str | None = None
        self._model: str | None = None
        self._dim = 768
        self._cache: dict[str, list[float]] = {}
        self._probed = False

    def _probe(self) -> None:
        """Find the llama-embedding binary and a .gguf model file."""
        if self._probed:
            return
        self._probed = True

        # Look for binary
        for path in self._BINARY_CANDIDATES:
            if os.path.isfile(path) and os.access(path, os.X_OK):
                self._binary = path
                break

        # Look for model
        for path in self._MODEL_CANDIDATES:
            if os.path.isfile(path):
                self._model = path
                break

        # Also auto-detect any .gguf in the working directory or ~/llama.cpp/models/
        if self._model is None:
            for base in [".", os.path.expanduser("~/llama.cpp"), "/usr/local/share/llama.cpp"]:
                models_dir = os.path.join(base, "models")
                if os.path.isdir(models_dir):
                    for fname in os.listdir(models_dir):
                        if fname.endswith(".gguf") and "embed" in fname.lower():
                            self._model = os.path.join(models_dir, fname)
                            break
                if self._model is not None:
                    break

    def is_available(self) -> bool:
        """Return True when both the binary and a model file exist."""
        self._probe()
        return self._binary is not None and self._model is not None

    def embed_text(self, text: str) -> list[float] | None:
        """Embed a single text via llama-embedding subprocess."""
        if not self.is_available():
            return None

        # Truncate very long text
        if len(text) > 12000:
            text = text[:12000]

        import subprocess as _subprocess
        import json as _json

        try:
            proc = _subprocess.run(
                [self._binary, "--model", self._model, "--prompt", text],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                return None

            # Parse output: usually JSON like [0.1, 0.2, ...] or {"embedding": [...]}
            output = proc.stdout.strip()
            if not output:
                return None

            # Try direct JSON array
            try:
                vec = _json.loads(output)
                if isinstance(vec, list) and all(isinstance(v, (int, float)) for v in vec):
                    return vec
            except _json.JSONDecodeError:
                pass

            # Try {"embedding": [...]}
            try:
                obj = _json.loads(output)
                if isinstance(obj, dict) and "embedding" in obj:
                    return obj["embedding"]
            except _json.JSONDecodeError:
                pass

            # Try to parse space-separated floats
            try:
                parts = output.replace("[", "").replace("]", "").replace(",", "").split()
                vec = [float(p) for p in parts if p]
                if len(vec) > 10:
                    return vec
            except (ValueError, TypeError):
                pass

            return None
        except Exception:
            return None

    def embed_batch(self, texts: list[str]) -> list[list[float]] | None:
        """Embed multiple texts locally (serial, one at a time)."""
        if not self.is_available() or not texts:
            return None
        results: list[list[float]] = []
        for t in texts:
            vec = self.embed_text(t)
            if vec is None:
                return None
            results.append(vec)
        return results

    def embed_query(self, text: str) -> list[float] | None:
        """Get embedding for a search query (cached in memory)."""
        if text in self._cache:
            return self._cache[text]
        vec = self.embed_text(text)
        if vec is not None:
            self._cache[text] = vec
        return vec


class _APIEmbedder:
    """Thin wrapper around module-level API embedding functions."""

    @staticmethod
    def is_available() -> bool:
        return is_available()

    @staticmethod
    def embed_text(text: str) -> list[float] | None:
        return embed_text(text)

    @staticmethod
    def embed_batch(texts: list[str]) -> list[list[float]] | None:
        return embed_batch(texts)

    @staticmethod
    def embed_query(text: str) -> list[float] | None:
        return embed_query(text)


def get_embedder():
    """Factory: return a LocalEmbedder if available, else an API wrapper.

    Returns ``None`` when neither local nor API embedding is available.
    """
    local = LocalEmbedder()
    if local.is_available():
        return local
    if is_available():
        return _APIEmbedder()
    return None
