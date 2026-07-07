"""SHA-256 hashing utilities for content deduplication."""

from __future__ import annotations

import hashlib


def content_hash(content: str) -> str:
    """Compute SHA-256 hex digest of content.

    Args:
        content: Text content to hash.

    Returns:
        64-character hex digest string.
    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def content_hash_short(content: str, length: int = 16) -> str:
    """Compute truncated SHA-256 hex digest of content.

    Args:
        content: Text content to hash.
        length: Number of hex characters to keep (default 16 = 64 bits).

    Returns:
        Truncated hex digest string.
    """
    return content_hash(content)[:length]
