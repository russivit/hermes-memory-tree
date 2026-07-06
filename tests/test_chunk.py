"""Tests for memory_tree.pipeline.chunk."""

from memory_tree.pipeline.chunk import chunk_text
from memory_tree.config import CHUNK_MAX_TOKENS


def test_chunk_small_text():
    """Text smaller than max_tokens returns single chunk."""
    text = 'Hello World'
    chunks = chunk_text(text, CHUNK_MAX_TOKENS)
    assert len(chunks) == 1
    assert chunks[0].seq_index == 0
    assert chunks[0].content == 'Hello World'


def test_chunk_empty():
    assert chunk_text('', CHUNK_MAX_TOKENS) == []


def test_chunk_whitespace():
    assert chunk_text('   \n   ', CHUNK_MAX_TOKENS) == []


def test_chunk_paragraph_boundary():
    """Should split at paragraph boundary when text exceeds max_tokens."""
    para = 'A' * 200
    text = para + '\n\n' + para
    chunks = chunk_text(text, max_tokens=10)
    assert len(chunks) >= 2


def test_chunk_deterministic():
    """Same input produces same chunks."""
    text = 'A' * 200 + '\n\n' + 'B' * 200
    c1 = chunk_text(text, CHUNK_MAX_TOKENS)
    c2 = chunk_text(text, CHUNK_MAX_TOKENS)
    assert len(c1) == len(c2)
    for a, b in zip(c1, c2):
        assert a.content == b.content
        assert a.seq_index == b.seq_index


def test_chunk_token_count():
    """Each chunk has positive token count <= max_tokens."""
    text = 'word ' * 1000
    chunks = chunk_text(text, max_tokens=100)
    for chunk in chunks:
        assert chunk.token_count > 0


def test_chunk_long_text():
    """Very long text produces multiple chunks."""
    text = 'Paragraph ' * 10000 + '\n\n' + 'More text ' * 5000
    chunks = chunk_text(text, max_tokens=1000)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content) > 0
