"""
Derive short, citation-aligned snippets from narrative sentences.

Uses comma/semicolon boundaries (no cross-clause n-grams), anchor overlap scoring,
and lexical boundary rules. Heavier NLP (e.g. spaCy ``noun_chunks``) can refine edges
later if we accept the dependency cost.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Set, Tuple

from app.core.narrative_snippet_format import truncate_snippet_at_word_boundary
from app.core.narrative_snippet_segmentation import segment_sentence_to_word_lists
from app.core.narrative_snippet_token_deny import (
    SNIPPET_END_DENY,
    SNIPPET_START_DENY,
    SNIPPET_START_DENY_ALWAYS,
)
from app.core.narrative_snippet_validators import (
    span_has_banned_relative_clause_fragment,
    span_has_incomplete_including_article,
    span_starts_with_orphan_possessive,
    token_is_orphan_possessive,
)
from app.core.stopwords import LABEL_STOPWORDS

_WORD_TOKENS = re.compile(r"[A-Za-z0-9']+")

_MIN_SNIPPET_WORDS = 3
_MAX_SNIPPET_WORDS = 6

_COMPLETION_BIGRAMS: Tuple[Tuple[str, str], ...] = (
    ("physical", "disabilities"),
    ("mental", "health"),
    ("floor", "lift"),
    ("bath", "lift"),
    ("care", "needs"),
)


def _normalize_token(token: str) -> str:
    return (token or "").strip().lower()


def _is_informative_token(token: str) -> bool:
    t = _normalize_token(token)
    if not t:
        return False
    if token_is_orphan_possessive(token):
        return False
    if t in LABEL_STOPWORDS:
        return False
    if t.isdigit():
        return False
    if len(t) < 2:
        return False
    return True


def _tokenize_words(text: str) -> List[str]:
    return _WORD_TOKENS.findall(text or "")


def _score_span_tokens(tokens: Sequence[str], anchors: Set[str]) -> Tuple[int, int]:
    anchor_hits = 0
    informative = 0
    for tok in tokens:
        if _is_informative_token(tok):
            informative += 1
        if _normalize_token(tok) in anchors:
            anchor_hits += 1
    return anchor_hits, informative


def _bad_span_start(first: str) -> bool:
    return _normalize_token(first) in SNIPPET_START_DENY


def _bad_span_start_always(first: str) -> bool:
    return _normalize_token(first) in SNIPPET_START_DENY_ALWAYS


def _bad_span_end(last: str) -> bool:
    return _normalize_token(last) in SNIPPET_END_DENY


def _trim_trailing_dangling_words(span_tokens: List[str]) -> List[str]:
    out = list(span_tokens)
    while len(out) > _MIN_SNIPPET_WORDS and out and _bad_span_end(out[-1]):
        out.pop()
    return out


def _maybe_extend_completion(tokens: List[str], start: int, end: int) -> int:
    if end >= len(tokens):
        return end
    prev = _normalize_token(tokens[end - 1])
    nxt = _normalize_token(tokens[end])
    for left, right in _COMPLETION_BIGRAMS:
        if prev == left and nxt == right:
            return end + 1
    return end


class NarrativeCitationSnippetDeriver:
    """
    Picks a short phrase using per-comma segments, anchor overlap, and boundary rules.

    Sentences are split at commas/semicolons so spans do not glue a subject in the
    next clause (e.g. ``fractures`` + ``Ken``). This avoids adding an NLP runtime;
    spaCy ``noun_chunks`` could be plugged in later as an optional refinement.
    """

    def __init__(self, *, max_chars: int) -> None:
        self._max_chars = max(24, max_chars)

    def derive(self, *, sentence_text: str, anchors: Set[str]) -> str:
        cleaned = " ".join((sentence_text or "").split())
        if not cleaned:
            return "Evidence"

        segments = segment_sentence_to_word_lists(cleaned)
        if not segments:
            return "Evidence"

        if len(segments) == 1:
            out = self._derive_from_tokens(segments[0], anchors)
            return out if out else "Evidence"

        best_text: Optional[str] = None
        best_key: Tuple[int, int, int, int] = (-1, -1, -1, -1)
        for seg_idx, seg_tokens in enumerate(segments):
            if len(seg_tokens) < _MIN_SNIPPET_WORDS:
                continue
            picked = self._derive_from_tokens_with_key(seg_tokens, anchors, segment_index=seg_idx)
            if not picked:
                continue
            text, key = picked
            if key > best_key:
                best_key = key
                best_text = text

        if best_text:
            return best_text

        flat = [w for s in segments for w in s]
        if len(flat) >= _MIN_SNIPPET_WORDS:
            out = self._derive_from_tokens(flat, anchors)
            if out:
                return out
        return "Evidence"

    def _derive_from_tokens_with_key(
        self,
        tokens: List[str],
        anchors: Set[str],
        *,
        segment_index: int,
    ) -> Optional[Tuple[str, Tuple[int, int, int, int]]]:
        for strict in (True, False):
            picked = self._best_ngram(tokens=tokens, anchors=anchors, strict_boundaries=strict)
            if not picked:
                continue
            start, end = picked
            end = _maybe_extend_completion(tokens, start, end)
            span_tokens = _trim_trailing_dangling_words(tokens[start:end])
            if not self._span_ok(span_tokens):
                continue
            if len(span_tokens) < _MIN_SNIPPET_WORDS:
                continue
            text = " ".join(span_tokens).strip()
            if len(text) > self._max_chars:
                text = truncate_snippet_at_word_boundary(text, max_chars=self._max_chars)
            ah, inf = _score_span_tokens(span_tokens, anchors)
            key = (ah, inf, -segment_index, -start)
            return text, key
        return None

    def _derive_from_tokens(self, tokens: List[str], anchors: Set[str]) -> Optional[str]:
        for strict in (True, False):
            picked = self._best_ngram(tokens=tokens, anchors=anchors, strict_boundaries=strict)
            if not picked:
                continue
            start, end = picked
            end = _maybe_extend_completion(tokens, start, end)
            span_tokens = _trim_trailing_dangling_words(tokens[start:end])
            if not self._span_ok(span_tokens):
                continue
            if len(span_tokens) < _MIN_SNIPPET_WORDS:
                continue
            text = " ".join(span_tokens).strip()
            if len(text) > self._max_chars:
                return truncate_snippet_at_word_boundary(text, max_chars=self._max_chars)
            return text
        picked_toks: List[str] = []
        for tok in tokens:
            if _is_informative_token(tok):
                picked_toks.append(tok)
            if len(picked_toks) >= _MIN_SNIPPET_WORDS:
                break
        if len(picked_toks) >= _MIN_SNIPPET_WORDS:
            trimmed = _trim_trailing_dangling_words(picked_toks[:_MAX_SNIPPET_WORDS])
            if len(trimmed) >= _MIN_SNIPPET_WORDS and self._span_ok(trimmed):
                return " ".join(trimmed)
        return None

    @staticmethod
    def _span_ok(span_tokens: List[str]) -> bool:
        if span_starts_with_orphan_possessive(span_tokens):
            return False
        if span_has_banned_relative_clause_fragment(span_tokens):
            return False
        if span_has_incomplete_including_article(span_tokens):
            return False
        return True

    def _best_ngram(
        self,
        *,
        tokens: List[str],
        anchors: Set[str],
        strict_boundaries: bool,
    ) -> Optional[Tuple[int, int]]:
        best: Optional[Tuple[int, int]] = None
        best_key: Tuple[int, int, int] = (-1, -1, -1)

        for n in range(_MIN_SNIPPET_WORDS, min(_MAX_SNIPPET_WORDS, len(tokens)) + 1):
            for i in range(0, len(tokens) - n + 1):
                end = i + n
                span = tokens[i:end]
                if _bad_span_end(span[-1]):
                    continue
                if _bad_span_start_always(span[0]):
                    continue
                if span_has_banned_relative_clause_fragment(span):
                    continue
                if span_has_incomplete_including_article(span):
                    continue
                if strict_boundaries and _bad_span_start(span[0]):
                    continue
                ah, inf = _score_span_tokens(span, anchors)
                key = (ah, inf, -i)
                if key > best_key:
                    best_key = key
                    best = (i, end)

        return best
