"""LLM helper utilities — semaphore and API call with retry logic.

Provides:
- LLMSemaphore: Concurrency limiter for LLM calls.
- call_llm: HTTP POST to OpenRouter API with timeout and retry.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from memory_tree.config import SEAL_LLM_SEMAPHORE

logger = logging.getLogger(__name__)


class LLMSemaphore:
    """A threading-based semaphore to limit concurrent LLM calls.

    Args:
        max_concurrent: Maximum number of concurrent LLM requests.
    """

    def __init__(self, max_concurrent: int = SEAL_LLM_SEMAPHORE) -> None:
        self._sem = threading.Semaphore(max_concurrent)

    def acquire(self) -> None:
        """Acquire the semaphore, blocking if at capacity."""
        self._sem.acquire()

    def release(self) -> None:
        """Release the semaphore."""
        self._sem.release()


def call_llm(
    messages: list[dict[str, str]],
    model: str = "openrouter/qwen/qwen-2.5-32b-instruct",
    max_tokens: int = 500,
    timeout: int = 30,
) -> str | None:
    """Call the OpenRouter API for LLM completion with retry logic.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.
        model: OpenRouter model identifier.
        max_tokens: Maximum tokens in the response.
        timeout: Request timeout in seconds.

    Returns:
        Response text string, or None on failure.

    Environment variables:
        OPENROUTER_API_KEY: API key for OpenRouter.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        logger.warning("OPENROUTER_API_KEY not set — LLM calls disabled")
        return None

    max_retries = 2
    last_error: str | None = None

    for attempt in range(max_retries + 1):
        try:
            return _do_call_llm(api_key, messages, model, max_tokens, timeout)
        except Exception as exc:
            last_error = str(exc)
            logger.warning(
                "LLM call attempt %d/%d failed: %s",
                attempt + 1,
                max_retries + 1,
                exc,
            )
            if attempt < max_retries:
                import time

                time.sleep(1 * (attempt + 1))  # Simple backoff

    logger.error("LLM call failed after %d attempts: %s", max_retries + 1, last_error)
    return None


def _do_call_llm(
    api_key: str,
    messages: list[dict[str, str]],
    model: str,
    max_tokens: int,
    timeout: int,
) -> str | None:
    """Execute a single HTTP POST to the OpenRouter API.

    Args:
        api_key: OpenRouter API key.
        messages: Message list for the completion.
        model: Model identifier.
        max_tokens: Max response tokens.
        timeout: Request timeout.

    Returns:
        Response text, or None on empty response.
    """
    import json
    import urllib.request

    url = "https://openrouter.ai/api/v1/chat/completions"

    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://hermes-agent.nousresearch.com",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            logger.warning("LLM API returned status %d", resp.status)
            return None

        response_data = json.loads(resp.read().decode("utf-8"))
        choices = response_data.get("choices", [])
        if not choices:
            return None

        content = choices[0].get("message", {}).get("content", "")
        return content.strip() if content else None
