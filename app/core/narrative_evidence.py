from __future__ import annotations

import re
from typing import Dict, List, Sequence, Set, Tuple

from fastapi import HTTPException, status

from app.core.models import CaseNoteRow, NarrativeEvidenceGroup, NarrativeEvidenceRow
from app.core.stopwords import LABEL_STOPWORDS

_CITATION_PATTERN = re.compile(r"\[([^\]]+)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Highlight snippets are intended for UI hover/underline.
# They MUST be short, but also meaningful enough to point the user to the key idea.
_MIN_SNIPPET_WORDS = 2
_MAX_SNIPPET_WORDS = 4


def extract_row_ids_from_text(text: str) -> List[int]:
    """
    Extract row_ids from inline citations like: [r12] or [r12, r13].

    Returns row_ids in first-seen order with duplicates removed.
    """
    found: List[int] = []
    seen: Set[int] = set()

    for match in _CITATION_PATTERN.finditer(text or ""):
        inside = match.group(1)
        for token in inside.split(","):
            t = token.strip()
            if not t:
                continue
            if t.startswith("r") and t[1:].isdigit():
                rid = int(t[1:])
                if rid not in seen:
                    seen.add(rid)
                    found.append(rid)
    return found


def strip_inline_citations(text: str) -> str:
    """Remove inline citations like [r12] or [r12, r13] from text."""
    return _CITATION_PATTERN.sub("", (text or "")).strip()


def segment_narrative_with_citations(text: str) -> List[str]:
    """
    Split narrative into sentence-like segments while preserving inline citations.

    The splitting is intentionally simple and deterministic.
    """
    cleaned = " ".join((text or "").replace("\n", " ").split())
    if not cleaned:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT.split(cleaned) if s and s.strip()]


def _tokenize_words(text: str) -> List[str]:
    """
    Tokenize into word-like items while preserving original casing.

    This is used for deterministic windowing (n-grams) to pick highlight snippets.
    """
    return re.findall(r"[A-Za-z0-9']+", text or "")


def _normalize_token(token: str) -> str:
    return (token or "").strip().lower()


def _is_informative_token(token: str) -> bool:
    """
    Determine whether a token is likely informative for short highlight snippets.
    """
    t = _normalize_token(token)
    if not t:
        return False
    if t in LABEL_STOPWORDS:
        return False
    if t.isdigit():
        return False
    if len(t) < 2:
        return False
    return True


def _build_anchor_tokens(
    *,
    sentence_text: str,
    cited_rows: Sequence[CaseNoteRow],
    dni_types: Sequence[str],
) -> Set[str]:
    """
    Build a set of anchor tokens used to choose a short highlight span.

    Anchors come primarily from cited row content (type + details). DNI types
    are included as additional anchors because they usually name a key event.
    """
    anchors: Set[str] = set()

    # Row-based anchors (preferred)
    for row in cited_rows:
        for tok in _tokenize_words(row.casenote_type):
            if _is_informative_token(tok):
                anchors.add(_normalize_token(tok))
        for tok in _tokenize_words(row.casenote_details):
            if _is_informative_token(tok):
                anchors.add(_normalize_token(tok))

    # DNI anchors (secondary)
    for dni in dni_types:
        for tok in _tokenize_words(dni or ""):
            if _is_informative_token(tok):
                anchors.add(_normalize_token(tok))

    # If anchors are empty, we will fall back to sentence-only heuristics.
    # We do not add sentence tokens here to keep anchors tied to source evidence.
    _ = sentence_text
    return anchors


def _score_ngram(ngram_tokens: Sequence[str], anchors: Set[str]) -> Tuple[int, int]:
    """
    Score an n-gram for highlight selection.

    Returns:
        (anchor_hits, informative_count)

    Anchor hits:
        number of tokens that appear in anchors.
    Informative count:
        number of tokens that are informative (non-stopword, non-trivial).
    """
    anchor_hits = 0
    informative_count = 0
    for tok in ngram_tokens:
        if _is_informative_token(tok):
            informative_count += 1
        if _normalize_token(tok) in anchors:
            anchor_hits += 1
    return anchor_hits, informative_count


def _pick_sentence_highlight(
    *,
    sentence_text: str,
    anchors: Set[str],
) -> str:
    """
    Pick a short highlight span from within the sentence.

    Policy:
    - Prefer a 2–4 word contiguous span (n-gram) that maximizes overlap with anchors.
    - If no anchor overlap exists, choose the earliest 2–4 word span with the most
      informative tokens.
    - Always return a substring derived from the sentence tokens for stable UI highlighting.
    """
    tokens = _tokenize_words(sentence_text)
    if not tokens:
        return "Evidence"

    best_span: List[str] = []
    best_score: Tuple[int, int, int] = (-1, -1, -1)
    # score tuple: (anchor_hits, informative_count, -start_index)

    for n in range(_MIN_SNIPPET_WORDS, _MAX_SNIPPET_WORDS + 1):
        for i in range(0, max(0, len(tokens) - n + 1)):
            span = tokens[i : i + n]
            anchor_hits, informative_count = _score_ngram(span, anchors)
            score = (anchor_hits, informative_count, -i)
            if score > best_score:
                best_score = score
                best_span = list(span)

    if best_span:
        # If anchors exist but we got zero hits, we still accept the best informative span.
        return " ".join(best_span).strip()

    # Hard fallback: first informative token(s)
    picked: List[str] = []
    for tok in tokens:
        if _is_informative_token(tok):
            picked.append(tok)
        if len(picked) >= _MIN_SNIPPET_WORDS:
            break
    return " ".join(picked).strip() if picked else "Evidence"


def build_grouped_narrative_evidence(
    *,
    narrative_with_citations: str,
    row_index: Dict[int, CaseNoteRow],
    dni_row_map: Dict[int, str],
) -> List[NarrativeEvidenceGroup]:
    """
    Build sentence-aligned evidence items from narrative with inline citations.

    IMPORTANT:
    - Evidence is generated PER SENTENCE (segment) in narrative order.
    - Snippet is a short highlight span extracted FROM WITHIN the sentence.
      It is not the full sentence and not a generic DNI label.
    - Each evidence item contains a nested list of cited rows.

    Raises:
        HTTPException(422) if:
        - citations refer to missing rows
        - no usable citations are found
    """
    evidence: List[NarrativeEvidenceGroup] = []

    segments = segment_narrative_with_citations(narrative_with_citations)
    for seg in segments:
        row_ids = extract_row_ids_from_text(seg)
        if not row_ids:
            continue

        sentence_clean = strip_inline_citations(seg)
        if not sentence_clean:
            continue

        cited_rows: List[CaseNoteRow] = []
        dni_types: List[str] = []
        rows_payload: List[NarrativeEvidenceRow] = []

        # Validate and build row payloads
        for rid in row_ids:
            row = row_index.get(rid)
            if not row:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={
                        "error": "Model output cited row_ids that do not exist in the ingested dataset.",
                        "missing_row_id": rid,
                    },
                )

            cited_rows.append(row)
            dni = dni_row_map.get(rid)
            if dni:
                dni_types.append(dni)

            rows_payload.append(
                NarrativeEvidenceRow(
                    row_id=row.row_id,
                    casenote_date=row.casenote_date,
                    casenote_type=row.casenote_type,
                    dni_type=dni,
                )
            )

        # Stable ordering: newest first (still one evidence item per sentence).
        rows_payload.sort(key=lambda r: r.casenote_date, reverse=True)

        anchors = _build_anchor_tokens(
            sentence_text=sentence_clean,
            cited_rows=cited_rows,
            dni_types=dni_types,
        )
        snippet = _pick_sentence_highlight(sentence_text=sentence_clean, anchors=anchors)

        evidence.append(
            NarrativeEvidenceGroup(
                snippet=snippet,
                rows=rows_payload,
            )
        )

    if not evidence:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Model output did not include any usable inline row_id citations.",
        )

    return evidence