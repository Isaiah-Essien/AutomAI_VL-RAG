"""Unit tests for deceased-flag handling in deterministic evidence retrieval."""
from __future__ import annotations

from datetime import datetime, timezone

from app.core.evidence_retriever import EvidenceRetriever
from app.core.models import CaseNoteRow
from app.db.taxonomy_constants import TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS
from app.services.dni_catalog import DniCatalog


def _dt(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, 0, tzinfo=timezone.utc)


def _row(
    *,
    row_id: int,
    details: str,
    deceased_flag: bool | None = None,
    considered_disabled: bool | None = None,
    lives_alone_flag: bool | None = None,
) -> CaseNoteRow:
    return CaseNoteRow(
        row_id=row_id,
        las_id=2022048,
        casenote_date=_dt(2024, 1, row_id + 1),
        casenote_type="Email (In)",
        casenote_details=details,
        deceased_flag=deceased_flag,
        considered_disabled=considered_disabled,
        lives_alone_flag=lives_alone_flag,
    )


def _retriever() -> EvidenceRetriever:
    return EvidenceRetriever(
        dni_catalog=DniCatalog(events=["Death", "Hospital Admission"]),
        max_rows_per_dni_event=2,
        snippet_char_limit=280,
        recent_context_rows=3,
    )


def test_deceased_flag_promotes_death_evidence_even_without_text_match() -> None:
    """A true deceased flag should create a high-priority Death evidence item."""
    rows = [
        _row(row_id=0, details="General update from family.", deceased_flag=None),
        _row(row_id=1, details="Care package changed recently.", deceased_flag=True),
    ]
    evidence = _retriever().build_patient_evidence(rows)
    death_items = [e for e in evidence.key_evidence if e.dni_event_type == "Death"]
    assert len(death_items) == 1
    assert "deceased_flag=1" in death_items[0].text_snippet
    assert any(c.row_id == 1 for c in death_items[0].citations)


def test_deceased_flag_deduplicates_against_text_matched_death_event() -> None:
    """Do not emit duplicate Death key evidence when flag and text both indicate death."""
    rows = [
        _row(row_id=0, details="The client has died at home.", deceased_flag=True),
        _row(row_id=1, details="Case closure discussion.", deceased_flag=True),
    ]
    evidence = _retriever().build_patient_evidence(rows)
    death_items = [e for e in evidence.key_evidence if e.dni_event_type == "Death"]
    assert len(death_items) == 1


def test_other_structured_flags_are_promoted_to_key_evidence() -> None:
    """Disability and lives-alone flags should be represented in key evidence."""
    rows = [
        _row(
            row_id=0,
            details="General update only.",
            considered_disabled=True,
            lives_alone_flag=True,
        ),
    ]
    evidence = _retriever().build_patient_evidence(rows)
    disability_items = [e for e in evidence.key_evidence if e.dni_event_type == "Disability"]
    lives_alone_items = [e for e in evidence.key_evidence if "lives_alone_flag" in e.tags]
    assert len(disability_items) == 1
    assert len(lives_alone_items) == 1
    assert disability_items[0].category.value == "dni_event"
    assert lives_alone_items[0].category.value == "risk"


def test_guide_terms_from_taxonomy_are_consumed_as_evidence() -> None:
    """Guide-term tables should act as retrieval knowledge base with citations."""
    retriever = EvidenceRetriever(
        dni_catalog=DniCatalog(events=["Death"]),
        max_rows_per_dni_event=2,
        snippet_char_limit=280,
        recent_context_rows=3,
        guide_terms_by_table={TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS: ["Falls Risk"]},
    )
    rows = [
        _row(row_id=0, details="Client has increased falls risk at home."),
        _row(row_id=1, details="No other issues."),
    ]
    evidence = retriever.build_patient_evidence(rows)
    guide_items = [e for e in evidence.key_evidence if "guide_term" in e.tags]
    assert len(guide_items) == 1
    assert guide_items[0].category.value == "risk"
    assert any(c.row_id == 0 for c in guide_items[0].citations)
