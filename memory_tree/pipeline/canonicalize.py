from typing import NamedTuple


class CanonicalizedResult(NamedTuple):
    canonicalized: str
    byte_size: int
    original_size: int


def canonicalize(text: str) -> CanonicalizedResult:
    if not text:
        return CanonicalizedResult('', 0, 0)
    original_size = len(text.encode('utf-8'))
    result = text.replace('\r\n', '\n').replace('\r', '\n')
    result = result.strip()
    result = result.encode('utf-8', errors='replace').decode('utf-8')
    byte_size = len(result.encode('utf-8'))
    return CanonicalizedResult(result, byte_size, original_size)
