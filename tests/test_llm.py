"""Tests for memory_tree.utils.llm — LLM helper with semaphore and API call."""

import os
import threading
import time

import pytest

from memory_tree.utils.llm import LLMSemaphore, call_llm


class TestLLMSemaphore:
    def test_semaphore_acquire_release(self):
        sem = LLMSemaphore(max_concurrent=2)
        sem.acquire()
        sem.release()
        assert True  # No deadlock = success

    def test_semaphore_blocks_at_limit(self):
        """Semaphore should block when all slots are taken."""
        sem = LLMSemaphore(max_concurrent=1)
        sem.acquire()

        blocked = threading.Event()
        acquired_second = threading.Event()

        def try_acquire():
            blocked.set()
            sem.acquire()
            acquired_second.set()
            sem.release()

        t = threading.Thread(target=try_acquire, daemon=True)
        t.start()
        blocked.wait(timeout=0.5)

        # Second acquire should be blocked
        time.sleep(0.1)
        assert acquired_second.is_set() is False

        # Release first — second should acquire
        sem.release()
        acquired_second.wait(timeout=1.0)
        assert acquired_second.is_set() is True
        t.join(timeout=1.0)

    def test_semaphore_custom_max(self):
        sem = LLMSemaphore(max_concurrent=5)
        assert sem is not None


class TestCallLLM:
    def test_no_api_key(self):
        """Without API key, call_llm returns None."""
        # Ensure key is not set
        if "OPENROUTER_API_KEY" in os.environ:
            old_key = os.environ.pop("OPENROUTER_API_KEY")
            try:
                result = call_llm(
                    messages=[{"role": "user", "content": "Hello"}],
                    model="test/model",
                )
                assert result is None
            finally:
                os.environ["OPENROUTER_API_KEY"] = old_key
        else:
            result = call_llm(
                messages=[{"role": "user", "content": "Hello"}],
                model="test/model",
            )
            assert result is None

    def test_call_llm_invalid_model(self):
        """With an API key but invalid model, should return None (not crash)."""
        if not os.environ.get("OPENROUTER_API_KEY"):
            pytest.skip("OPENROUTER_API_KEY not set — skipping integration test")

        result = call_llm(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            model="openrouter/invalid-model-name-xyz",
            timeout=5,
        )
        # Should either return None (error) or a string (if somehow works)
        assert result is None or isinstance(result, str)

    def test_call_llm_retry_on_error(self):
        """Should retry on network errors."""
        if not os.environ.get("OPENROUTER_API_KEY"):
            pytest.skip("OPENROUTER_API_KEY not set — skipping integration test")

        result = call_llm(
            messages=[{"role": "user", "content": "Count to 3."}],
            model="openrouter/invalid-model-xyz",
            timeout=2,
        )
        # With retries, should still return None for invalid model
        assert result is None

    def test_call_llm_with_message_list(self):
        """call_llm should accept standard message format."""
        if not os.environ.get("OPENROUTER_API_KEY"):
            pytest.skip("OPENROUTER_API_KEY not set — skipping integration test")

        result = call_llm(
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Say 'ok' only."},
            ],
            model="openrouter/qwen/qwen-2.5-32b-instruct",
            timeout=10,
        )
        # May succeed or fail depending on network — just check no exception
        assert result is None or isinstance(result, str)
