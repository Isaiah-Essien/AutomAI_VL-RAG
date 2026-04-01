"""Pytest fixtures for Redcar tests."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core.models import CaseNoteRow, Citation, EvidenceCategory, EvidenceItem, PatientEvidence, PatientDemographics, Sex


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
