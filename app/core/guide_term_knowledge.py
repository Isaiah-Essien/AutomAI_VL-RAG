"""Guide-term knowledge matching for case-note retrieval (non-embedding, citation-backed)."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

from app.core.models import CaseNoteRow, Citation, EvidenceCategory, EvidenceItem
from app.db.taxonomy_constants import (
    TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS,
)

_GUIDE_TABLE_TO_CATEGORY = {
    TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES: EvidenceCategory.medical,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS: EvidenceCategory.care_arrangement,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS: EvidenceCategory.risk,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS: EvidenceCategory.other,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS: EvidenceCategory.other,
}


def _normalize_text(text: str) -> str:
    s = text.lower()
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokens(term: str) -> List[str]:
    return [t for t in re.split(r"[^a-zA-Z0-9]+", term.lower()) if len(t.strip()) >= 3]


def _pick_earliest_and_latest(rows: Sequence[CaseNoteRow], max_items: int = 2) -> List[CaseNoteRow]:
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: r.casenote_date)
    picked = [ordered[0]]
    if max_items > 1 and ordered[-1].row_id != ordered[0].row_id:
        picked.append(ordered[-1])
    return picked[:max_items]


def _to_citation(row: CaseNoteRow) -> Citation:
    return Citation(
        row_id=row.row_id,
        casenote_date=row.casenote_date,
        casenote_type=row.casenote_type,
    )


def _snippet(text: str, char_limit: int) -> str:
    s = (text or "").strip()
    if len(s) <= char_limit:
        return s
    return s[: char_limit - 1].rstrip() + "…"


def build_guide_term_evidence(
    *,
    rows: Sequence[CaseNoteRow],
    guide_terms_by_table: Dict[str, List[str]],
    snippet_char_limit: int,
) -> List[EvidenceItem]:
    """
    Match stored guide terms against case-note text and produce citation-backed evidence.

    One evidence item is emitted per matched guide term, with earliest+latest citations.
    """
    if not rows or not guide_terms_by_table:
        return []

    row_text = [(r, _normalize_text(f"{r.casenote_type} {r.casenote_details}")) for r in rows]
    out: List[EvidenceItem] = []

    for table_name, terms in guide_terms_by_table.items():
        category = _GUIDE_TABLE_TO_CATEGORY.get(table_name, EvidenceCategory.other)
        seen = set()
        for term in terms:
            raw = (term or "").strip()
            if not raw or raw in seen:
                continue
            seen.add(raw)
            term_norm = _normalize_text(raw)
            term_tokens = _tokens(raw)
            matched_rows: List[CaseNoteRow] = []
            for row, text_norm in row_text:
                if term_norm and term_norm in text_norm:
                    matched_rows.append(row)
                    continue
                if term_tokens and all(tok in text_norm for tok in term_tokens):
                    matched_rows.append(row)
            if not matched_rows:
                continue
            picked = _pick_earliest_and_latest(matched_rows, max_items=2)
            out.append(
                EvidenceItem(
                    category=category,
                    text_snippet=_snippet(
                        f"Guide term match ({table_name}): {raw}. "
                        f"Evidence: {_snippet(picked[0].casenote_details, 120)}",
                        snippet_char_limit,
                    ),
                    citations=[_to_citation(r) for r in picked],
                    dni_event_type=None,
                    tags=["guide_term", table_name, raw],
                )
            )
    return out
