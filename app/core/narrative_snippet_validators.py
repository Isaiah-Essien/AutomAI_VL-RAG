"""Reject pathological citation snippet token spans without an NLP runtime."""

from __future__ import annotations

from typing import Sequence


def _norm(t: str) -> str:
    return (t or "").strip().lower()


def span_has_banned_relative_clause_fragment(tokens: Sequence[str]) -> bool:
    """Reject ``of which`` / ``one of which`` (relative-clause glue)."""
    toks = [_norm(t) for t in tokens]
    for i in range(len(toks) - 1):
        if toks[i] == "of" and toks[i + 1] == "which":
            return True
    for i in range(len(toks) - 2):
        if toks[i] == "one" and toks[i + 1] == "of" and toks[i + 2] == "which":
            return True
    return False


def span_has_incomplete_including_article(tokens: Sequence[str]) -> bool:
    """
    Reject ``… including a …`` / ``… including an …`` (head noun often cut off).

    Example: ``multiple health conditions including a history`` (should cite
    conditions + diagnoses, not ``including a history``).
    """
    toks = [_norm(t) for t in tokens]
    for i in range(len(toks) - 1):
        if toks[i] == "including" and toks[i + 1] in ("a", "an"):
            return True
    return False
