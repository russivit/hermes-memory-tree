"""Tests for memory_tree.lifecycle.sealer — LLM summarizer with fallback."""

import pytest

from memory_tree.lifecycle.sealer import Sealer, SealResult
from memory_tree.config import SEAL_FALLBACK_CHARS


class TestSealer:
    def test_empty_texts(self):
        sealer = Sealer()
        result = sealer.summarize([])
        assert result.summary == ""
        assert result.token_count == 0
        assert result.method == "fallback"

    def test_fallback_single_text(self):
        sealer = Sealer()
        texts = ["This is a single short text for testing."]
        result = sealer.summarize(texts)
        assert len(result.summary) > 0
        assert result.method == "fallback"  # No API key in test env
        assert result.token_count > 0

    def test_fallback_multiple_texts(self):
        sealer = Sealer()
        texts = [
            "First paragraph of content.",
            "Second paragraph with more details.",
            "Third paragraph to summarise.",
        ]
        result = sealer.summarize(texts)
        assert result.summary is not None
        assert "First" in result.summary
        assert "Third" in result.summary

    def test_fallback_truncation(self):
        """Very long texts should be truncated to SEAL_FALLBACK_CHARS."""
        sealer = Sealer()
        # Create texts that exceed the fallback limit
        long_text = "A long paragraph. " * 1000
        texts = [long_text, long_text]
        result = sealer.summarize(texts)
        # Fallback summary should be capped
        assert len(result.summary) <= SEAL_FALLBACK_CHARS + 10  # small tolerance for "..."

    def test_fallback_truncation_marker(self):
        """Truncated content should end with '...'."""
        sealer = Sealer()
        very_long = "word " * 5000
        result = sealer.summarize([very_long])
        # Since it exceeds fallback limit, should be truncated
        if len(result.summary) >= SEAL_FALLBACK_CHARS:
            assert result.summary.endswith("...") or result.summary.endswith("...")

    def test_seal_result_type(self):
        sealer = Sealer()
        texts = ["Some text to summarise."]
        result = sealer.summarize(texts)
        assert isinstance(result, SealResult)
        assert hasattr(result, "summary")
        assert hasattr(result, "token_count")
        assert hasattr(result, "method")

    def test_fallback_whitespace_only(self):
        sealer = Sealer()
        result = sealer.summarize(["   ", "\n\n", ""])
        assert result.summary == ""
        assert result.token_count == 0

    def test_custom_model(self):
        """Custom model should not affect fallback behaviour."""
        sealer = Sealer(model="custom/model")
        texts = ["Test content here."]
        result = sealer.summarize(texts)
        assert result.method == "fallback"
        assert len(result.summary) > 0
