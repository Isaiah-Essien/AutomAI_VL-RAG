"""Reject pathological citation snippet token spans without an NLP runtime."""

from __future__ import annotations

from typing import Sequence


def _norm(t: str) -> str:
    return (t or "").strip().lower()


_ORPHAN_POSSESSIVE_TOKENS = frozenset({"'s", "\u2019s"})


def token_is_orphan_possessive(token: str) -> bool:
    """True when the token is a bare possessive (subject missing), e.g. ``'s`` alone."""
    return _norm(token) in _ORPHAN_POSSESSIVE_TOKENS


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


def span_starts_with_orphan_possessive(tokens: Sequence[str]) -> bool:
    """Reject spans whose first token is orphan ``'s`` (meaningless without a head noun)."""
    return bool(tokens) and token_is_orphan_possessive(tokens[0])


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
