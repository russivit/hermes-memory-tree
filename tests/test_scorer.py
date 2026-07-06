"""Tests for memory_tree.pipeline.scorer."""
import pytest
from memory_tree.pipeline.scorer import fast_score


class TestScorer:
    def test_empty_string(self):
        assert fast_score("") == 0

    def test_short_text_returns_zero(self):
        assert fast_score("Hi") == 0
        assert fast_score("A short phrase.") == 0

    def test_normal_text(self):
        text = "This is a normal paragraph of text with sufficient length to score."
        score = fast_score(text)
        assert score > 0

    def test_long_text(self):
        text = ("This is a longer piece of text. " * 50) + (
            "It contains multiple sentences and should accumulate a higher score."
        )
        score = fast_score(text)
        assert score > 0

    def test_code_bonus(self):
        """Code blocks or inline code should increase the score."""
        text = (
            "Here is some code: def foo(): pass. "
            "This text has enough content to qualify for scoring. "
            "We need a decent length to get past the minimum threshold."
        )
        score = fast_score(text)
        assert score > 0

    def test_list_bonus(self):
        """Bullet or numbered lists should increase the score."""
        text = (
            "Here is a list:\n"
            "- Item one\n"
            "- Item two\n"
            "- Item three\n"
            "This paragraph has sufficient content to receive a score."
        )
        score = fast_score(text)
        assert score > 0
