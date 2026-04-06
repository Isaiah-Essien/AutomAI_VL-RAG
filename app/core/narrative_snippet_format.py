"""Length formatting helpers for narrative citation snippets."""

from __future__ import annotations


def truncate_snippet_at_word_boundary(text: str, *, max_chars: int) -> str:
    """Trim ``text`` to ``max_chars`` on a space; append an ellipsis when truncated."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "Evidence"
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars < 4:
        return cleaned[:max_chars]
    window = cleaned[:max_chars]
    last_space = window.rfind(" ")
    if last_space > max_chars // 3:
        return window[:last_space].rstrip() + "…"
    return window.rstrip() + "…"
