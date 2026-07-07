"""Tests for memory_tree.skill_evolver — PatternExtractor, SkillCompiler, PatternStore."""

from __future__ import annotations

import os
import tempfile

import pytest

from memory_tree.skill_evolver.skill_evolver import (
    PatternExtractor,
    SkillCompiler,
    PatternStore,
)


# ── PatternExtractor tests ──────────────────────────────────────────────


class TestPatternExtractor:
    """Tests for PatternExtractor."""

    def test_finds_repeated_tools(self):
        """Detects tool invocations appearing in multiple chunks."""
        chunks = [
            {"content": "I ran terminal('ls -la') to list files"},
            {"content": "Then I used terminal('git status') again"},
            {"content": "I also used web_search('python') for docs"},
        ]
        patterns = PatternExtractor.extract_patterns_from_chunks(chunks)
        tool_patterns = [p for p in patterns if p["pattern_type"] == "tool_invocation"]
        assert any(p["pattern_example"] == "terminal()" for p in tool_patterns)
        assert any(p for p in tool_patterns if p["frequency"] >= 2)

    def test_finds_repeated_commands(self):
        """Detects repeated shell commands."""
        chunks = [
            {"content": "I ran: pip install requests"},
            {"content": "Then: pip install flask"},
            {"content": "Also: python -m pytest tests/"},  
        ]
        patterns = PatternExtractor.extract_patterns_from_chunks(chunks)
        cmd_patterns = [p for p in patterns if p["pattern_type"] == "shell_command"]
        # pip install should appear twice
        assert any("pip install" in str(p) and p["frequency"] >= 2 for p in cmd_patterns)

    def test_finds_error_patterns(self):
        """Detects recurring error handling patterns."""
        chunks = [
            {"content": "try:\n    result = func()\nexcept ValueError:\n    pass"},
            {"content": "try:\n    other_func()\nexcept KeyError:\n    pass"},
            {"content": "retry with max_attempts=3 and delay=2"},
        ]
        patterns = PatternExtractor.extract_patterns_from_chunks(chunks)
        error_patterns = [p for p in patterns if p["pattern_type"] == "error_handling"]
        assert len(error_patterns) >= 1

    def test_returns_empty_for_non_repetitive(self):
        """Unique content with no repetition returns empty patterns."""
        chunks = [
            {"content": "Unique one-time content here"},
            {"content": "Completely different text without tools or errors"},
        ]
        patterns = PatternExtractor.extract_patterns_from_chunks(chunks)
        assert patterns == []

    def test_empty_chunks(self):
        """Empty chunk list returns empty patterns."""
        patterns = PatternExtractor.extract_patterns_from_chunks([])
        assert patterns == []

    def test_chunks_without_content_key(self):
        """Chunks without 'content' key are skipped."""
        chunks = [{"id": "1"}, {"id": "2"}]
        patterns = PatternExtractor.extract_patterns_from_chunks(chunks)
        assert patterns == []


# ── SkillCompiler tests ─────────────────────────────────────────────────


class TestSkillCompiler:
    """Tests for SkillCompiler."""

    def test_generates_valid_yaml_frontmatter(self):
        """Compiled SKILL.md has valid YAML frontmatter."""
        patterns = [
            {"pattern_type": "tool_invocation", "pattern_example": "terminal()",
             "frequency": 5, "context": "Used in 5 chunks"},
        ]
        content = SkillCompiler.compile_to_skillmd(
            patterns, "test-skill", "A test skill"
        )
        assert "---" in content  # frontmatter delimiters exist
        assert "name: test-skill" in content
        assert "description: A test skill" in content

    def test_includes_numbered_steps(self):
        """Workflow section contains numbered steps."""
        patterns = [
            {"pattern_type": "tool_invocation", "pattern_example": "terminal()",
             "frequency": 5, "context": "Used in 5 chunks"},
            {"pattern_type": "shell_command", "pattern_example": "pip install",
             "frequency": 3, "context": "Used in 3 chunks"},
        ]
        content = SkillCompiler.compile_to_skillmd(
            patterns, "test-skill", "A test skill"
        )
        assert "## Workflow" in content
        assert "1." in content
        assert "2." in content

    def test_includes_pitfalls_when_errors_found(self):
        """Pitfalls section includes error patterns when present."""
        patterns = [
            {"pattern_type": "error_handling", "pattern_example": "try-except",
             "frequency": 3, "context": "Error handling in 3 chunks"},
        ]
        content = SkillCompiler.compile_to_skillmd(
            patterns, "test-skill", "A test skill"
        )
        assert "## Pitfalls" in content
        assert "try-except" in content

    def test_no_pitfalls_when_no_errors(self):
        """Pitfalls section shows no-errors message when empty."""
        patterns = [
            {"pattern_type": "tool_invocation", "pattern_example": "terminal()",
             "frequency": 5, "context": "Used in 5 chunks"},
        ]
        content = SkillCompiler.compile_to_skillmd(
            patterns, "test-skill", "A test skill"
        )
        assert "## Pitfalls" in content
        assert "No error patterns" in content

    def test_save_skill_creates_file(self):
        """save_skill writes the content to a file."""
        content = "---\nname: save-test\n---\n\n# Save Test\n"
        path = SkillCompiler.save_skill(content, output_path="/tmp/_test_skill_save.skill.md")
        assert os.path.exists(path)
        with open(path) as f:
            assert f.read() == content
        os.remove(path)


# ── PatternStore tests ──────────────────────────────────────────────────


class TestPatternStore:
    """Tests for PatternStore."""

    def test_store_and_retrieve(self):
        """Adding patterns and retrieving them works."""
        store = PatternStore()
        patterns = [
            {"pattern_type": "tool_invocation", "pattern_example": "terminal()",
             "frequency": 5, "context": "test"},
        ]
        count = store.add_patterns(patterns)
        assert count == 1
        top = store.get_top_patterns(5)
        assert len(top) == 1
        assert top[0]["pattern_example"] == "terminal()"

    def test_duplicate_merge(self):
        """Same pattern added twice merges frequencies."""
        store = PatternStore()
        patterns = [
            {"pattern_type": "tool_invocation", "pattern_example": "terminal()",
             "frequency": 3, "context": "test"},
        ]
        store.add_patterns(patterns)
        store.add_patterns(patterns)
        top = store.get_top_patterns(5)
        assert top[0]["frequency"] == 6

    def test_get_top_n(self):
        """get_top_patterns returns top N by frequency."""
        store = PatternStore()
        for i in range(5):
            store.add_patterns([
                {"pattern_type": "tool", "pattern_example": f"tool_{i}()",
                 "frequency": i * 10, "context": "test"},
            ])
        top = store.get_top_patterns(3)
        assert len(top) == 3
        assert top[0]["frequency"] >= top[1]["frequency"] >= top[2]["frequency"]

    def test_clear(self):
        """Clear resets the store."""
        store = PatternStore()
        store.add_patterns([
            {"pattern_type": "test", "pattern_example": "example()",
             "frequency": 1, "context": "test"},
        ])
        store.clear()
        assert store.get_top_patterns() == []

    def test_empty_store(self):
        """Empty store returns empty list."""
        store = PatternStore()
        assert store.get_top_patterns() == []
