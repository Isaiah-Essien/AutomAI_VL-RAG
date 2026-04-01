"""Integration tests for summary generation with windowing."""
from __future__ import annotations

from datetime import datetime, timezone

from app.core.models import CaseNoteRow
from app.core.summary_data_profile import build_summary_data_profile
from app.core.windowing import EvidenceWindower, WindowConfig
from app.prompts.redcar_prompt_v1 import RedcarPromptV1


def _utc_dt(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, 0, tzinfo=timezone.utc)


class TestSummaryWithWindowing:
    """Integration tests for summary + windowing flow."""

    def test_windowing_produces_chunk_texts(self, sample_patient_evidence) -> None:
        """Evidence windower produces chunks for long evidence."""
        evidence = sample_patient_evidence
        config = WindowConfig(max_chars=50, max_chunks=4)
        windower = EvidenceWindower(config)
        chunks = windower.window_evidence(evidence)
        assert len(chunks) >= 1
        assert any("KEY EVIDENCE" in c for c in chunks)
        assert any("CURRENT CONTEXT" in c or "CURRENT" in c for c in chunks)

    def test_prompt_builder_accepts_chunk_texts(self, sample_patient_evidence) -> None:
        """RedcarPromptV1 builds prompt from chunk_texts when provided."""
        evidence = sample_patient_evidence
        chunk_texts = ["Chunk 1 content", "Chunk 2 content"]
        prompt = RedcarPromptV1.build(evidence, chunk_texts=chunk_texts)
        assert "Chunk 1 content" in prompt
        assert "Chunk 2 content" in prompt
        assert "---" in prompt

    def test_prompt_builder_without_chunks(self, sample_patient_evidence) -> None:
        """RedcarPromptV1 builds from evidence when chunk_texts is None."""
        evidence = sample_patient_evidence
        prompt = RedcarPromptV1.build(evidence)
        assert "KEY EVIDENCE" in prompt
        assert "Disability" in prompt

    def test_prompt_includes_raw_case_note_chunks(self, sample_patient_evidence) -> None:
        """Raw DB chunk texts appear before structured evidence when provided."""
        evidence = sample_patient_evidence
        raw_chunks = ['{"type": "case_note", "row_id": 0, "casenote_details": "Full note text."}']
        prompt = RedcarPromptV1.build(
            evidence,
            chunk_texts=["KEY EVIDENCE only"],
            raw_case_note_chunk_texts=raw_chunks,
        )
        assert "RAW CASE NOTES FROM DATABASE" in prompt
        assert "Full note text." in prompt
        assert "STRUCTURED EVIDENCE" in prompt
        assert "KEY EVIDENCE only" in prompt

    def test_prompt_includes_data_coverage_when_profile_provided(
        self,
        sample_patient_evidence,
    ) -> None:
        """Prepare-phase profile injects DATA COVERAGE and dynamic word band."""
        evidence = sample_patient_evidence
        rows = [
            CaseNoteRow(
                row_id=0,
                las_id=100,
                casenote_date=_utc_dt(2024, 1, 1),
                casenote_type="Visit",
                casenote_details="First contact.",
            ),
            CaseNoteRow(
                row_id=1,
                las_id=100,
                casenote_date=_utc_dt(2024, 8, 1),
                casenote_type="Visit",
                casenote_details="Follow-up after long gap.",
            ),
        ]
        profile = build_summary_data_profile(rows)
        prompt = RedcarPromptV1.build(evidence, data_profile=profile)
        assert "DATA COVERAGE" in prompt
        assert "40" in prompt and "80" in prompt
        assert "long gap" in prompt.lower()

    def test_prompt_legacy_word_band_without_profile(self, sample_patient_evidence) -> None:
        """Omitting data_profile keeps 150–220 wording."""
        evidence = sample_patient_evidence
        prompt = RedcarPromptV1.build(evidence)
        assert "150-220" in prompt.replace(" ", "")
        assert "DATA COVERAGE" not in prompt
