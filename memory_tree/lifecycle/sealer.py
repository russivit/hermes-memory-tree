"""LLM Summarizer for bucket seal — primary LLM with fallback truncation.

The Sealer attempts to summarise bucket contents via OpenRouter API.
If the API is unavailable, it falls back to concatenation + truncation.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

from memory_tree.config import (
    SEAL_PRIMARY_MODEL,
    SEAL_FALLBACK_CHARS,
    SEAL_MAX_SUMMARY_WORDS,
)
from memory_tree.utils.llm import call_llm

logger = logging.getLogger(__name__)


class SealResult(NamedTuple):
    """Result of a seal summarization operation.

    Attributes:
        summary: The generated summary text.
        token_count: Approximate token count of the summary.
        method: 'llm' if LLM succeeded, 'fallback' if fallback was used.
    """

    summary: str
    token_count: int
    method: str


class Sealer:
    """Summarizer for bucket seal. Uses LLM first, falls back to truncation.

    Args:
        model: The OpenRouter model ID to use for summarization.
    """

    def __init__(self, model: str = SEAL_PRIMARY_MODEL) -> None:
        self.model = model

    def summarize(
        self,
        texts: list[str],
        max_words: int = SEAL_MAX_SUMMARY_WORDS,
    ) -> SealResult:
        """Summarise a list of texts into a concise summary.

        Attempts LLM summarization first. If the LLM call fails or
        returns empty text, falls back to concatenation + truncation.

        Args:
            texts: List of text strings to summarise.
            max_words: Maximum number of words in the summary.

        Returns:
            SealResult with the summary, token count, and method used.
        """
        if not texts:
            return SealResult(summary="", token_count=0, method="fallback")

        # Combine texts into a single document
        combined = "\n\n".join(texts)
        if not combined.strip():
            return SealResult(summary="", token_count=0, method="fallback")

        # Try LLM first
        llm_result = self._llm_summarize(combined, max_words)
        if llm_result is not None:
            tokens = max(1, len(llm_result) // 4)
            return SealResult(summary=llm_result, token_count=tokens, method="llm")

        # Fallback: concatenation + truncation
        fallback = self._fallback_summarize(texts, SEAL_FALLBACK_CHARS)
        tokens = max(1, len(fallback) // 4)
        return SealResult(summary=fallback, token_count=tokens, method="fallback")

    def _llm_summarize(self, text: str, max_words: int) -> str | None:
        """Attempt LLM-based summarization via OpenRouter API.

        Args:
            text: Full text to summarise.
            max_words: Maximum words in summary.

        Returns:
            Summary string, or None on failure.
        """
        system_prompt = (
            "You are a precise summarization assistant. "
            "Summarize the following text concisely, preserving key facts, "
            "entities, and relationships. "
            f"Respond in at most {max_words} words. "
            "Do not add commentary — just the summary."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        try:
            result = call_llm(messages, model=self.model, max_tokens=500)
            if result and result.strip():
                return result.strip()
        except Exception as exc:
            logger.warning("LLM summarization failed: %s", exc)

        return None

    def _fallback_summarize(
        self,
        texts: list[str],
        max_chars: int = SEAL_FALLBACK_CHARS,
    ) -> str:
        """Fallback summarization via concatenation + truncation.

        Takes the first text elements until the total character limit
        is reached, with a brief prefix indicating it is a truncated
        summary.

        Args:
            texts: List of texts to summarise.
            max_chars: Maximum character length.

        Returns:
            Truncated summary string.
        """
        parts: list[str] = []
        total = 0

        # Take the first text fully, then subsequent ones until limit
        for t in texts:
            stripped = t.strip()
            if not stripped:
                continue
            if total + len(stripped) + 2 > max_chars:
                remaining = max_chars - total - 3  # for "..."
                if remaining > 20:
                    parts.append(stripped[:remaining] + "...")
                    total += remaining + 3
                break
            parts.append(stripped)
            total += len(stripped) + 2

        if not parts:
            return "[empty]"

        result = " | ".join(parts)
        if len(result) > max_chars:
            result = result[:max_chars] + "..."

        return result
