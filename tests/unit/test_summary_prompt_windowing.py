"""Unit tests for summary prompt windowing (raw DB + structured evidence)."""
from __future__ import annotations

from app.services.summary_prompt_windowing import SummaryPromptWindowingBuilder
from app.utils.windowing_defaults import WindowingDefaultValues as WD
from app.utils.windowing_preprocessing_config import default_windowing_settings


class TestSummaryPromptWindowingBuilder:
    """Tests for SummaryPromptWindowingBuilder."""

    def test_disabled_returns_none_chunks(self, sample_case_note_rows, sample_patient_evidence) -> None:
        """When windowing is off, chunk lists are None and chunks_used is 1."""
        w = default_windowing_settings(enabled=False)
        out = SummaryPromptWindowingBuilder.build(
            patient_rows=sample_case_note_rows,
            patient_evidence=sample_patient_evidence,
            windowing=w,
        )
        assert out.evidence_chunk_texts is None
        assert out.raw_case_note_chunk_texts is None
        assert out.chunks_used == 1

    def test_enabled_includes_raw_and_evidence_chunks(self, sample_case_note_rows, sample_patient_evidence) -> None:
        """When windowing is on, both raw and evidence chunk lists are populated."""
        w = default_windowing_settings(
            enabled=True,
            max_chars_per_chunk=50_000,
            overlap_chars=WD.OVERLAP_CHARS,
            max_llm_chunks=WD.MAX_LLM_CHUNKS,
        )
        out = SummaryPromptWindowingBuilder.build(
            patient_rows=sample_case_note_rows,
            patient_evidence=sample_patient_evidence,
            windowing=w,
        )
        assert out.evidence_chunk_texts is not None
        assert len(out.evidence_chunk_texts) >= 1
        assert out.raw_case_note_chunk_texts is not None
        assert len(out.raw_case_note_chunk_texts) >= 1
        joined_raw = "\n".join(out.raw_case_note_chunk_texts)
        assert "casenote_details" in joined_raw or "row_id" in joined_raw
        assert out.chunks_used >= 2

    def test_raw_optional_when_include_raw_false(self, sample_case_note_rows, sample_patient_evidence) -> None:
        """Structured evidence chunks still apply when raw inclusion is off."""
        w = default_windowing_settings(
            enabled=True,
            max_chars_per_chunk=50_000,
            include_raw_case_notes=False,
        )
        out = SummaryPromptWindowingBuilder.build(
            patient_rows=sample_case_note_rows,
            patient_evidence=sample_patient_evidence,
            windowing=w,
        )
        assert out.raw_case_note_chunk_texts is None
        assert out.evidence_chunk_texts is not None
        assert out.chunks_used >= 1
