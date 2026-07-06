from typing import NamedTuple

from memory_tree.utils.token_counter import count_tokens


class Chunk(NamedTuple):
    content: str
    seq_index: int
    token_count: int


def _find_split_at_paragraph(text: str, max_tokens: int) -> int:
    """Find split point at paragraph boundary (double newline)."""
    paragraphs = text.split('\n\n')
    if len(paragraphs) < 2:
        return -1

    cumulative = ''
    for i, para in enumerate(paragraphs[:-1]):
        if cumulative:
            candidate = cumulative + '\n\n' + para
        else:
            candidate = para
        tokens = count_tokens(candidate)
        if tokens > max_tokens:
            if cumulative:
                return len(cumulative)
            return -1
        cumulative = candidate

    candidate = cumulative + '\n\n' + paragraphs[-1]
    tokens = count_tokens(candidate)
    if tokens > max_tokens and cumulative:
        return len(cumulative)
    return -1


def _find_split_at_sentence(text: str, max_tokens: int) -> int:
    """Find split point at sentence boundary (.!?). Uses binary search for speed."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) < 2:
        return -1

    # Binary search for the last sentence that keeps us under max_tokens
    lo, hi = 0, len(sentences) - 2
    best = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = ' '.join(sentences[:mid + 1])
        tokens = count_tokens(candidate)
        if tokens <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    if best < 0:
        return -1
    # Return character position after the last accepted sentence
    prefix = ' '.join(sentences[:best + 1])
    return len(prefix)


def _find_split_at_word(text: str, max_tokens: int) -> int:
    """Find split point at word boundary (space). Uses binary search for speed."""
    import re
    # Split on any whitespace, preserving the original segment boundaries
    words = re.split(r'(\s+)', text)
    if len(words) < 2:
        return -1

    # Binary search for the last word that keeps us under max_tokens
    lo, hi = 0, len(words) - 1
    best = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        # Reconstruct prefix up to this word (including separators)
        prefix = ''.join(words[:mid + 1])
        tokens = count_tokens(prefix)
        if tokens <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    if best < 0:
        return -1
    # Return character position after the last word that fit
    prefix = ''.join(words[:best + 1])
    return len(prefix)


def chunk_text(text: str, max_tokens: int = 3000) -> list[Chunk]:
    """Deterministic text chunking.

    Chunk text at ≤max_tokens boundaries. Tries paragraph (\\n\\n) first,
    then sentence (.!?), then word (space), then hard character cutoff.
    """
    if not text or not text.strip():
        return []

    remaining = text.strip()
    chunks: list[Chunk] = []
    seq = 0

    while remaining:
        token_count = count_tokens(remaining)
        if token_count <= max_tokens:
            chunks.append(Chunk(remaining, seq, token_count))
            break

        # Try paragraph split
        split_at = _find_split_at_paragraph(remaining, max_tokens)
        if split_at <= 0:
            split_at = _find_split_at_sentence(remaining, max_tokens)
        if split_at <= 0:
            split_at = _find_split_at_word(remaining, max_tokens)

        if split_at <= 0:
            # Hard character cutoff at max_tokens via binary search
            lo, hi = 1, len(remaining)
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                t = count_tokens(remaining[:mid])
                if t <= max_tokens:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            tail = remaining[best:]
            if tail and count_tokens(tail) < max_tokens // 10 and chunks:
                chunks[-1] = Chunk(
                    chunks[-1].content + '\n' + remaining,
                    chunks[-1].seq_index,
                    count_tokens(chunks[-1].content + '\n' + remaining),
                )
                break

            piece = remaining[:best].strip()
            if piece:
                chunks.append(Chunk(piece, seq, count_tokens(piece)))
                seq += 1
            remaining = remaining[best:].strip()
        else:
            piece = remaining[:split_at].strip()
            if piece:
                chunks.append(Chunk(piece, seq, count_tokens(piece)))
                seq += 1
            remaining = remaining[split_at:].strip()

    return chunks
