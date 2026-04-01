from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from app.core.guide_term_knowledge import build_guide_term_evidence
from app.core.models import (
    CaseNoteRow,
    Citation,
    EvidenceCategory,
    EvidenceItem,
    PatientDemographics,
    PatientEvidence,
    Sex,
)
from app.services.dni_catalog import DniCatalog


@dataclass(frozen=True)
class EvidenceRetriever:
    """
    Deterministic evidence retrieval for RAG without embeddings.

    - Matches DNI event labels against case note type/details text
    - Extracts safeguarding evidence based on CASENOTE TYPE
    - Adds recent context evidence for "current situation" anchoring

    All returned items include citations for backlinking.
    """

    dni_catalog: DniCatalog
    max_rows_per_dni_event: int
    snippet_char_limit: int
    recent_context_rows: int
    guide_terms_by_table: Dict[str, List[str]] = field(default_factory=dict)

    def build_patient_evidence(self, patient_rows: Sequence[CaseNoteRow]) -> PatientEvidence:
        if not patient_rows:
            raise ValueError("patient_rows is empty; cannot build evidence.")

        las_ids = {r.las_id for r in patient_rows}
        if len(las_ids) != 1:
            raise ValueError(f"patient_rows must contain exactly one LAS ID; got: {sorted(las_ids)}")

        rows = sorted(patient_rows, key=lambda r: r.casenote_date)
        demographics = self._build_demographics(rows)

        key_evidence: List[EvidenceItem] = []
        current_context: List[EvidenceItem] = []

        structured_flag_evidence, skip_dni_events = self._retrieve_structured_flag_evidence(rows)
        key_evidence.extend(structured_flag_evidence)
        key_evidence.extend(self._retrieve_dni_evidence(rows, skip_events_normalized=skip_dni_events))
        key_evidence.extend(
            build_guide_term_evidence(
                rows=rows,
                guide_terms_by_table=self.guide_terms_by_table,
                snippet_char_limit=self.snippet_char_limit,
            )
        )
        key_evidence.extend(self._retrieve_safeguarding_evidence(rows))
        current_context.extend(self._retrieve_recent_context(rows))

        return PatientEvidence(
            demographics=demographics,
            total_rows=len(rows),
            key_evidence=key_evidence,
            window_summaries=[],
            current_context=current_context,
        )

    def _build_demographics(self, rows: Sequence[CaseNoteRow]) -> PatientDemographics:
        las_id = rows[0].las_id

        def first_non_empty(attr: str) -> Optional[str]:
            for r in rows:
                v = getattr(r, attr, None)
                if v is not None and str(v).strip():
                    return str(v).strip()
            return None

        gender_raw = first_non_empty("gender")
        gender = self._normalize_gender(gender_raw)

        return PatientDemographics(
            las_id=las_id,
            gender=gender,
            ethnicity=first_non_empty("ethnicity"),
            religion=first_non_empty("religion"),
            lsoa_code=first_non_empty("lsoa_code"),
            housing_provider=first_non_empty("housing_provider"),
        )

    @staticmethod
    def _normalize_gender(value: Optional[str]) -> Optional[Sex]:
        if not value:
            return None
        v = value.strip().lower()
        if v == "male":
            return Sex.male
        if v == "female":
            return Sex.female
        if v == "unknown":
            return Sex.unknown
        return None

    # DNI Retrieval

    def _retrieve_dni_evidence(
        self,
        rows: Sequence[CaseNoteRow],
        *,
        skip_events_normalized: Optional[Set[str]] = None,
    ) -> List[EvidenceItem]:
        results: List[EvidenceItem] = []
        events = self.dni_catalog.as_list()
        skip_norm = skip_events_normalized or set()

        row_text: List[Tuple[CaseNoteRow, str]] = [
            (r, self._normalize_text(f"{r.casenote_type} {r.casenote_details}")) for r in rows
        ]

        for event in events:
            if self._normalize_text(event) in skip_norm:
                continue
            matched_rows = self._match_event_to_rows(event, row_text)
            if not matched_rows:
                continue

            picked = self._pick_earliest_and_latest(matched_rows, self.max_rows_per_dni_event)
            citations = [self._to_citation(r) for r in picked]
            snippet = self._make_snippet(picked[0].casenote_details)

            results.append(
                EvidenceItem(
                    category=EvidenceCategory.dni_event,
                    dni_event_type=event,
                    text_snippet=snippet,
                    citations=citations,
                    tags=[],
                )
            )

        return results

    def _retrieve_structured_flag_evidence(
        self,
        rows: Sequence[CaseNoteRow],
    ) -> Tuple[List[EvidenceItem], Set[str]]:
        """Promote source boolean flags into explicit evidence and DNI de-dup hints."""
        out: List[EvidenceItem] = []
        skip_dni_events: Set[str] = set()

        deceased_rows = [r for r in rows if r.deceased_flag is True]
        if deceased_rows:
            picked = self._pick_earliest_and_latest(deceased_rows, max_items=2)
            out.append(
                EvidenceItem(
                    category=EvidenceCategory.dni_event,
                    dni_event_type="Death",
                    text_snippet="Source deceased flag is set (deceased_flag=1). Treat as high-priority status.",
                    citations=[self._to_citation(r) for r in picked],
                    tags=["deceased_flag"],
                )
            )
            skip_dni_events.add("death")

        disabled_rows = [r for r in rows if r.considered_disabled is True]
        if disabled_rows:
            picked = self._pick_earliest_and_latest(disabled_rows, max_items=2)
            out.append(
                EvidenceItem(
                    category=EvidenceCategory.dni_event,
                    dni_event_type="Disability",
                    text_snippet="Source disability flag is set (considered_disabled=1).",
                    citations=[self._to_citation(r) for r in picked],
                    tags=["considered_disabled"],
                )
            )
            skip_dni_events.add("disability")

        lives_alone_rows = [r for r in rows if r.lives_alone_flag is True]
        if lives_alone_rows:
            picked = self._pick_earliest_and_latest(lives_alone_rows, max_items=2)
            out.append(
                EvidenceItem(
                    category=EvidenceCategory.risk,
                    dni_event_type=None,
                    text_snippet="Source lives-alone flag is set (lives_alone_flag=1).",
                    citations=[self._to_citation(r) for r in picked],
                    tags=["lives_alone_flag"],
                )
            )

        return out, skip_dni_events

    def _match_event_to_rows(
        self,
        event: str,
        row_text: Sequence[Tuple[CaseNoteRow, str]],
    ) -> List[CaseNoteRow]:
        event_norm = self._normalize_text(event)
        event_tokens = self._event_tokens(event)

        matched: List[CaseNoteRow] = []
        for row, text_norm in row_text:
            if event_norm and event_norm in text_norm:
                matched.append(row)
                continue
            if event_tokens and all(tok in text_norm for tok in event_tokens):
                matched.append(row)

        return matched

    @staticmethod
    def _event_tokens(event: str) -> List[str]:
        tokens = re.split(r"[^a-zA-Z0-9]+", event.lower())
        tokens = [t.strip() for t in tokens if t and t.strip()]
        return [t for t in tokens if len(t) >= 3]

    # Safeguarding Retrieval

    def _retrieve_safeguarding_evidence(self, rows: Sequence[CaseNoteRow]) -> List[EvidenceItem]:
        matched = [r for r in rows if "safeguarding" in r.casenote_type.lower()]
        if not matched:
            return []

        picked = self._pick_earliest_and_latest(matched, max_items=2)
        citations = [self._to_citation(r) for r in picked]

        return [
            EvidenceItem(
                category=EvidenceCategory.safeguarding,
                text_snippet=self._make_snippet(picked[0].casenote_details),
                citations=citations,
                dni_event_type=None,
                tags=[],
            )
        ]

    # Recent Context Retrieval

    def _retrieve_recent_context(self, rows: Sequence[CaseNoteRow]) -> List[EvidenceItem]:
        if not rows or self.recent_context_rows <= 0:
            return []

        recent = list(rows[-self.recent_context_rows :])
        citations = [self._to_citation(r) for r in recent]

        combined = " | ".join(self._make_snippet(r.casenote_details, limit=120) for r in recent)

        return [
            EvidenceItem(
                category=EvidenceCategory.other,
                text_snippet=self._make_snippet(combined),
                citations=citations,
                dni_event_type=None,
                tags=["recent_context"],
            )
        ]

    # Helpers

    @staticmethod
    def _normalize_text(text: str) -> str:
        s = text.lower()
        s = re.sub(r"[\r\n\t]+", " ", s)
        s = re.sub(r"[^a-z0-9 ]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @staticmethod
    def _pick_earliest_and_latest(rows: Sequence[CaseNoteRow], max_items: int) -> List[CaseNoteRow]:
        if not rows:
            return []
        ordered = sorted(rows, key=lambda r: r.casenote_date)
        picked = [ordered[0]]
        if max_items > 1 and ordered[-1].row_id != ordered[0].row_id:
            picked.append(ordered[-1])
        return picked[:max_items]

    def _make_snippet(self, text: str, *, limit: Optional[int] = None) -> str:
        lim = limit if limit is not None else self.snippet_char_limit
        s = (text or "").strip()
        if len(s) <= lim:
            return s
        return s[: lim - 1].rstrip() + "…"

    @staticmethod
    def _to_citation(row: CaseNoteRow) -> Citation:
        return Citation(
            row_id=row.row_id,
            casenote_date=row.casenote_date,
            casenote_type=row.casenote_type,
        )