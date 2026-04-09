"""Tests for Redcar prompt variable map (Langfuse + local parity)."""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.models import Citation, EvidenceCategory, EvidenceItem, PatientDemographics, PatientEvidence, Sex
from pathlib import Path

from app.prompts.redcar_prompt_v1 import USER_PROMPT_BODY, RedcarPromptV1, langfuse_summary_user_prompt_text


def _minimal_evidence() -> PatientEvidence:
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
        casenote_date=datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        casenote_type="Telephone Call",
    )
    return PatientEvidence(
        demographics=demographics,
        total_rows=1,
        key_evidence=[
            EvidenceItem(
                category=EvidenceCategory.dni_event,
                text_snippet="Example.",
                citations=[citation],
                dni_event_type="Disability",
            )
        ],
        window_summaries=[],
        current_context=[],
    )


def test_langfuse_reference_file_matches_export() -> None:
    """``reference/langfuse_summary_user_prompt.txt`` must stay in sync with code (copy-paste for Langfuse UI)."""
    ref = Path(__file__).resolve().parents[2] / "app" / "prompts" / "reference" / "langfuse_summary_user_prompt.txt"
    assert ref.read_text(encoding="utf-8") == langfuse_summary_user_prompt_text()


def test_user_prompt_includes_major_claims_guidance() -> None:
    """Major-claims taxonomy block must be part of the compiled user message."""
    assert "MAJOR CLAIMS AND CITATIONS" in USER_PROMPT_BODY
    assert "Placement & living situation" in USER_PROMPT_BODY


def test_render_from_variable_map_matches_build() -> None:
    ev = _minimal_evidence()
    vm = RedcarPromptV1.build_variable_map(
        evidence=ev,
        chunk_texts=None,
        raw_case_note_chunk_texts=None,
        data_profile=None,
    )
    assert RedcarPromptV1.render_user_message(vm) == RedcarPromptV1.build(evidence=ev)
