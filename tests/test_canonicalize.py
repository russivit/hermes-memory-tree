"""Tests for memory_tree.pipeline.canonicalize."""

from memory_tree.pipeline.canonicalize import canonicalize


def test_canonicalize_normal_text():
    result = canonicalize('  Hello World  ')
    assert result.canonicalized == 'Hello World'
    assert result.byte_size > 0
    assert result.original_size > result.byte_size


def test_canonicalize_crlf():
    result = canonicalize('line1\r\nline2\r\nline3')
    assert result.canonicalized == 'line1\nline2\nline3'
    assert '\r\n' not in result.canonicalized


def test_canonicalize_mixed():
    result = canonicalize('line1\r\nline2\nline3\rline4')
    assert result.canonicalized == 'line1\nline2\nline3\nline4'
    assert '\r' not in result.canonicalized
    assert result.canonicalized.count('\n') == 3


def test_canonicalize_empty():
    result = canonicalize('')
    assert result.canonicalized == ''
    assert result.byte_size == 0


def test_canonicalize_whitespace():
    result = canonicalize('   \n  \n  ')
    assert result.canonicalized == ''


def test_canonicalize_unicode():
    text = 'héllo wörld — café ☕ 日本語'
    result = canonicalize(text)
    assert 'héllo' in result.canonicalized
    assert '日本語' in result.canonicalized
    assert '☕' in result.canonicalized


def test_canonicalize_byte_size():
    text = 'Hello World'
    result = canonicalize(text)
    expected = len('Hello World'.encode('utf-8'))
    assert result.byte_size == expected
