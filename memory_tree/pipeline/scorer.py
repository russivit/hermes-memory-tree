def fast_score(text: str) -> float:
    from memory_tree.config import SCORE_MIN_LENGTH
    if not text or len(text) < SCORE_MIN_LENGTH:
        return 0.0
    score = min(1.0, (len(text) / 500) * 0.7 + 0.1)
    if '```' in text:
        score += 0.1
    if any(text.startswith(c) for c in ['- ', '* ', '1. ']) or '\n- ' in text or '\n* ' in text:
        score += 0.1
    if '|' in text and '---' in text:
        score += 0.1
    if text.startswith('#') or '\n#' in text:
        score += 0.05
    return min(1.0, score)
