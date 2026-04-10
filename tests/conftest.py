"""Pytest fixtures for Redcar tests."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core.models import CaseNoteRow, Citation, EvidenceCategory, EvidenceItem, PatientEvidence, PatientDemographics, Sex


@pytest.fixture
def required_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minimal env so ``get_settings()`` can load in unit tests."""
    monkeypatch.setenv("REDCAR_XLSX_PASSWORD", "pw")
    monkeypatch.setenv("AI_GATEWAY_KEY", "k")
    monkeypatch.setenv("DNI_CSV_PATH", "./data/dni.csv")
    monkeypatch.setenv("ADMIN_API_KEY", "admin")
    monkeypatch.setenv("LLM_PRIMARY_MODEL", "m1")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "m2")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "350")
    monkeypatch.setenv("LLM_PRIMARY_TIMEOUT_SECONDS", "50")
    monkeypatch.setenv("LLM_FALLBACK_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("RETRIEVER_MAX_ROWS_PER_DNI_EVENT", "2")
    monkeypatch.setenv("RETRIEVER_SNIPPET_CHAR_LIMIT", "280")
    monkeypatch.setenv("RETRIEVER_RECENT_CONTEXT_ROWS", "5")
    monkeypatch.setenv("TURSO_DATABASE_URL", "libsql://example.turso.io")
    monkeypatch.setenv("TURSO_AUTH_TOKEN", "tok")


def _make_datetime(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def sample_case_note_rows() -> list[CaseNoteRow]:
    """Sample case note rows for testing."""
    return [
        CaseNoteRow(
            row_id=0,
            las_id=100,
            casenote_date=_make_datetime(2024, 1, 15),
            casenote_type="Telephone Call (Out)",
            casenote_details="Discussed care arrangements with family.",
        ),
        CaseNoteRow(
            row_id=1,
            las_id=100,
            casenote_date=_make_datetime(2024, 2, 20),
            casenote_type="Safeguarding Review",
            casenote_details="Safeguarding concerns raised and addressed.",
        ),
        CaseNoteRow(
            row_id=2,
            las_id=100,
            casenote_date=_make_datetime(2024, 3, 10),
            casenote_type="Disability Assessment",
            casenote_details="Capability questionnaire completed.",
        ),
    ]


@pytest.fixture
def sample_patient_evidence() -> PatientEvidence:
    """Sample PatientEvidence for testing."""
    demographics = PatientDemographics(
        las_id=100,
        gender=Sex.male,
        ethnicity="White British",
        religion=None,
        lsoa_code="E010001",
        housing_provider=None,
    )
    citation = Citation(
        row_id=0,
        casenote_date=_make_datetime(2024, 1, 15),
        casenote_type="Telephone Call",
    )
    key_evidence = [
        EvidenceItem(
            category=EvidenceCategory.dni_event,
            text_snippet="Capability questionnaire completed.",
            citations=[citation],
            dni_event_type="Disability",
        ),
    ]
    return PatientEvidence(
        demographics=demographics,
        total_rows=3,
        key_evidence=key_evidence,
        window_summaries=[],
        current_context=[],
    )
