"""Self-evolving skills — extracts patterns from agent traces and compiles SKILL.md."""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from typing import Any


# ── PatternExtractor ────────────────────────────────────────────────────


class PatternExtractor:
    """Extract recurring patterns from agent trace chunks.

    Analyzes chunk content for repeated tool calls, command patterns,
    and error handling patterns.
    """

    # Tool invocation patterns
    _TOOL_RE = re.compile(
        r"\b(terminal|web_search|web_extract|read_file|write_file|patch|"
        r"browser_navigate|browser_click|browser_type|delegate_task|"
        r"execute_code|vision_analyze|memory|clarify)\s*\("
    )

    # Command patterns (tool name as dedup key)
    _COMMAND_PATTERNS: list[tuple[str, re.Pattern]] = [
        ("pip install", re.compile(r"\bpip\s+install\s+(\S+)")),
        ("pip install -r", re.compile(r"\bpip\s+install\s+-r\s+\S+")),
        ("npm install", re.compile(r"\bnpm\s+install")),
        ("npm run", re.compile(r"\bnpm\s+run\s+\S+")),
        ("git add", re.compile(r"\bgit\s+add\s+")),
        ("git commit", re.compile(r"\bgit\s+commit\s+")),
        ("git push", re.compile(r"\bgit\s+push")),
        ("git clone", re.compile(r"\bgit\s+clone\s+\S+")),
        ("git init", re.compile(r"\bgit\s+init")),
        ("python -m pytest", re.compile(r"\bpython\s+-m\s+pytest")),
        ("python -m", re.compile(r"\bpython\s+-m\s+\S+")),
        ("uv", re.compile(r"\buv\s+\S+")),
        ("npx", re.compile(r"\bnpx\s+\S+")),
        ("cd", re.compile(r"\bcd\s+\S+")),
        ("mkdir", re.compile(r"\bmkdir\s+-p\s+\S+")),
        ("chmod", re.compile(r"\bchmod\s+")),
        ("docker run", re.compile(r"\bdocker\s+run")),
        ("docker build", re.compile(r"\bdocker\s+build")),
        ("docker compose", re.compile(r"\bdocker\s+compose")),
    ]

    # Error handling patterns
    _ERROR_PATTERNS: list[tuple[str, re.Pattern]] = [
        ("try-except", re.compile(r"\btry\b[\s\S]{0,200}\bexcept\b")),
        ("retry loop", re.compile(r"\bretry\b.*\b(max_attempts|delay|backoff)")),
        ("exception type", re.compile(
            r"\b(ValueError|TypeError|KeyError|IndexError|AttributeError|"
            r"FileNotFoundError|ImportError|ModuleNotFoundError|"
            r"ConnectionError|TimeoutError|OSError|RuntimeError|"
            r"sqlite3\.OperationalError|subprocess\.CalledProcessError)\b"
        )),
        ("if error", re.compile(r"\bif\s+.*\b(error|exception|fail)\b")),
        ("raise", re.compile(r"\braise\s+\w+")),
    ]

    @staticmethod
    def extract_patterns_from_chunks(
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Extract recurring patterns from chunk content.

        Args:
            chunks: List of dicts with at minimum 'content' keys.

        Returns:
            List of {pattern_type, pattern_example, frequency, context} dicts.
        """
        texts = [c.get("content", "") for c in chunks if c.get("content")]
        if not texts:
            return []

        patterns: list[dict[str, Any]] = []

        patterns.extend(PatternExtractor._find_repeated_tools(texts))
        patterns.extend(PatternExtractor._find_repeated_commands(texts))
        patterns.extend(PatternExtractor._find_error_patterns(texts))

        return patterns

    @staticmethod
    def _find_repeated_tools(texts: list[str]) -> list[dict[str, Any]]:
        """Find tool invocations appearing in multiple chunks."""
        tool_counts: Counter[str] = Counter()

        for text in texts:
            tools_found = set()
            for match in PatternExtractor._TOOL_RE.finditer(text):
                tools_found.add(match.group(1))
            for tool in tools_found:
                tool_counts[tool] += 1

        results = []
        for tool, count in tool_counts.most_common(10):
            if count >= 2:
                results.append({
                    "pattern_type": "tool_invocation",
                    "pattern_example": f"{tool}()",
                    "frequency": count,
                    "context": f"Tool '{tool}' appeared in {count} chunks",
                })
        return results

    @staticmethod
    def _find_repeated_commands(texts: list[str]) -> list[dict[str, Any]]:
        """Find repeated shell commands in chunk content."""
        cmd_counts: Counter[str] = Counter()

        for text in texts:
            cmds_found = set()
            for cmd_name, pattern in PatternExtractor._COMMAND_PATTERNS:
                if pattern.search(text):
                    cmds_found.add(cmd_name)
            for cmd in cmds_found:
                cmd_counts[cmd] += 1

        results = []
        for cmd, count in cmd_counts.most_common(10):
            if count >= 2:
                # Find example
                example = ""
                for cmd_name, pattern in PatternExtractor._COMMAND_PATTERNS:
                    if cmd_name == cmd:
                        for text in texts:
                            m = pattern.search(text)
                            if m:
                                example = m.group(0)[:60]
                                break
                        break
                results.append({
                    "pattern_type": "shell_command",
                    "pattern_example": example,
                    "frequency": count,
                    "context": f"Command '{cmd}' appeared in {count} chunks",
                })
        return results

    @staticmethod
    def _find_error_patterns(texts: list[str]) -> list[dict[str, Any]]:
        """Find recurring error handling patterns."""
        error_counts: Counter[str] = Counter()

        for text in texts:
            errors_found = set()
            for err_name, pattern in PatternExtractor._ERROR_PATTERNS:
                if pattern.search(text):
                    errors_found.add(err_name)
            for err in errors_found:
                error_counts[err] += 1

        results = []
        for err, count in error_counts.most_common(10):
            if count >= 2:
                # Find example
                example = ""
                for err_name, pattern in PatternExtractor._ERROR_PATTERNS:
                    if err_name == err:
                        for text in texts:
                            m = pattern.search(text)
                            if m:
                                example = m.group(0)[:80].replace("\n", " ")
                                break
                        break
                results.append({
                    "pattern_type": "error_handling",
                    "pattern_example": example,
                    "frequency": count,
                    "context": f"Error pattern '{err}' appeared in {count} chunks",
                })
        return results


# ── SkillCompiler ────────────────────────────────────────────────────────


class SkillCompiler:
    """Compile discovered patterns into SKILL.md format."""

    @staticmethod
    def compile_to_skillmd(
        patterns: list[dict[str, Any]],
        skill_name: str,
        description: str,
    ) -> str:
        """Generate SKILL.md content from extracted patterns.

        Args:
            patterns: List of pattern dicts from PatternExtractor.
            skill_name: Name for the skill.
            description: Description for the skill.

        Returns:
            SKILL.md formatted string.
        """
        lines: list[str] = []

        # YAML frontmatter
        lines.append("---")
        lines.append(f"name: {skill_name}")
        lines.append(f"description: {description}")
        lines.append("version: 0.1.0")  # not available here
        lines.append("generated_by: skill-evolver")
        lines.append("auto_generated: true")
        lines.append("---")
        lines.append("")

        # Title
        lines.append(f"# {skill_name}")
        lines.append("")
        lines.append(description)
        lines.append("")

        # Workflow section (numbered steps)
        lines.append("## Workflow")
        lines.append("")
        if patterns:
            # Sort by frequency descending
            sorted_patterns = sorted(
                patterns, key=lambda p: -p["frequency"]
            )
            for i, p in enumerate(sorted_patterns, 1):
                lines.append(f"{i}. **{p['pattern_type'].replace('_', ' ').title()}**: `{p['pattern_example']}`")
                lines.append(f"   - {p['context']}")
            lines.append("")
        else:
            lines.append("No patterns discovered yet.")
            lines.append("")

        # Pitfalls section
        lines.append("## Pitfalls")
        lines.append("")
        error_patterns = [p for p in patterns if p["pattern_type"] == "error_handling"]
        if error_patterns:
            lines.append("The following error patterns were observed:")
            lines.append("")
            for p in error_patterns:
                lines.append(f"- **{p['pattern_example']}**")
                lines.append(f"  - Frequency: {p['frequency']}")
            lines.append("")
        else:
            lines.append("No error patterns discovered yet.")
            lines.append("")

        # Examples section
        lines.append("## Examples")
        lines.append("")
        tool_patterns = [p for p in patterns if p["pattern_type"] == "tool_invocation"]
        if tool_patterns:
            lines.append("### Common tool usage patterns")
            lines.append("")
            for p in tool_patterns[:5]:
                lines.append(f"- `{p['pattern_example']}` — {p['context']}")
            lines.append("")
        else:
            lines.append("No examples discovered yet.")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def save_skill(
        skillmd_content: str,
        output_path: str | None = None,
    ) -> str:
        """Save compiled skill to file.

        Args:
            skillmd_content: SKILL.md content string.
            output_path: File path. Default: 'skill_outputs/<name>.skill.md'.

        Returns:
            Path where the file was saved.
        """
        if output_path is None:
            # Extract name from content
            name_match = re.search(r"^name:\s*(.+)$", skillmd_content, re.MULTILINE)
            name = name_match.group(1).strip() if name_match else "unnamed"
            output_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "skill_outputs",
            )
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"{name}.skill.md")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(skillmd_content)

        return os.path.abspath(output_path)


# ── PatternStore ─────────────────────────────────────────────────────────


class PatternStore:
    """In-memory store for extracted patterns."""

    def __init__(self) -> None:
        self._patterns: dict[str, dict[str, Any]] = {}

    def add_patterns(self, patterns: list[dict[str, Any]]) -> int:
        """Add patterns to the store. Merges duplicates by type+example.

        Args:
            patterns: List of pattern dicts.

        Returns:
            Number of patterns in the store after addition.
        """
        for p in patterns:
            key = f"{p['pattern_type']}::{p['pattern_example']}"
            if key in self._patterns:
                self._patterns[key]["frequency"] += p["frequency"]
            else:
                self._patterns[key] = dict(p)
        return len(self._patterns)

    def get_top_patterns(self, n: int = 10) -> list[dict[str, Any]]:
        """Return top N patterns by frequency.

        Args:
            n: Maximum number of patterns to return.

        Returns:
            List of pattern dicts sorted by frequency descending.
        """
        sorted_patterns = sorted(
            self._patterns.values(),
            key=lambda p: -p["frequency"],
        )
        return sorted_patterns[:n]

    def clear(self) -> None:
        """Reset the store."""
        self._patterns.clear()
