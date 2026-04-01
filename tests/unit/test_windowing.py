"""Unit tests for windowing module."""
from __future__ import annotations

from app.core.models import CaseNoteRow
from app.core.windowing import (
    CaseNoteEventSerializer,
    CaseNoteWindower,
    EvidenceEventSerializer,
    EvidenceWindower,
    WindowConfig,
    window_case_notes,
    window_patient_evidence,
)
from app.utils.windowing_defaults import WindowingDefaultValues as WD


class TestWindowConfig:
    """Tests for WindowConfig."""

    def test_default_values(self) -> None:
        config = WindowConfig()
        assert config.max_chars == WD.MAX_CHARS_PER_CHUNK
        assert config.overlap_chars == WD.OVERLAP_CHARS
        assert config.max_chunks == WD.MAX_LLM_CHUNKS
        assert config.hard_max_event_chars == WD.HARD_MAX_EVENT_CHARS

    def test_custom_values(self) -> None:
        config = WindowConfig(max_chars=12_000, overlap_chars=1_000, max_chunks=4)
        assert config.max_chars == 12_000
        assert config.overlap_chars == 1_000
        assert config.max_chunks == 4


class TestCaseNoteEventSerializer:
    """Tests for CaseNoteEventSerializer."""

    def test_to_event(self, sample_case_note_rows: list) -> None:
        rows = sample_case_note_rows
        event = CaseNoteEventSerializer.to_event(rows[0])
        assert event["type"] == "case_note"
        assert event["row_id"] == 0
        assert event["las_id"] == 100
        assert "casenote_date" in event
        assert "casenote_details" in event
        assert "deceased_flag" in event
        assert "considered_disabled" in event
        assert "lives_alone_flag" in event

    def test_to_text_truncates_long_event(self) -> None:
        event = {"type": "case_note", "details": "x" * 100_000}
        text = CaseNoteEventSerializer.to_text(event, hard_max=100)
        assert len(text) <= 120
        assert "(truncated)" in text


class TestCaseNoteWindower:
    """Tests for CaseNoteWindower."""

    def test_window_rows_small_input(self, sample_case_note_rows: list) -> None:
        rows = sample_case_note_rows
        config = WindowConfig(max_chars=50_000, max_chunks=10)
        windower = CaseNoteWindower(config)
        chunks = list(windower.window_rows(rows))
        assert len(chunks) == 1
        assert "chunk_index" in chunks[0]
        assert "text" in chunks[0]
        assert "row_id" in chunks[0]["text"] or "0" in chunks[0]["text"]

    def test_window_rows_respects_max_chunks(self, sample_case_note_rows: list) -> None:
        base = sample_case_note_rows
        long_rows = [
            CaseNoteRow(
                row_id=i,
                las_id=100,
                casenote_date=base[0].casenote_date,
                casenote_type="Note",
                casenote_details="x" * 3000,
            )
            for i in range(15)
        ]
        config = WindowConfig(max_chars=5_000, max_chunks=3)
        windower = CaseNoteWindower(config)
        chunks = list(windower.window_rows(long_rows))
        assert len(chunks) <= 3


class TestEvidenceEventSerializer:
    """Tests for EvidenceEventSerializer."""

    def test_item_to_line_dni(self, sample_patient_evidence) -> None:
        evidence = sample_patient_evidence
        item = evidence.key_evidence[0]
        line = EvidenceEventSerializer.item_to_line(item)
        assert "DNI Event" in line
        assert "Disability" in line
        assert "[r0]" in line or "r0" in line

    def test_item_to_line_category(self) -> None:
        from app.core.models import EvidenceCategory, EvidenceItem, Citation
        from datetime import datetime, timezone
        item = EvidenceItem(
            category=EvidenceCategory.safeguarding,
            text_snippet="Safeguarding review.",
            citations=[
                Citation(
                    row_id=1,
                    casenote_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
                    casenote_type="Review",
                ),
            ],
            dni_event_type=None,
        )
        line = EvidenceEventSerializer.item_to_line(item)
        assert "safeguarding" in line.lower()
        assert "r1" in line


class TestEvidenceWindower:
    """Tests for EvidenceWindower."""

    def test_window_evidence_small(self, sample_patient_evidence) -> None:
        evidence = sample_patient_evidence
        config = WindowConfig(max_chars=50_000, max_chunks=10)
        windower = EvidenceWindower(config)
        chunks = windower.window_evidence(evidence)
        assert len(chunks) >= 1
        assert "KEY EVIDENCE" in chunks[0]
        assert "CURRENT CONTEXT" in chunks[0]

    def test_window_evidence_respects_max_chunks(self, sample_patient_evidence) -> None:
        evidence = sample_patient_evidence
        config = WindowConfig(max_chars=100, max_chunks=2)
        windower = EvidenceWindower(config)
        chunks = windower.window_evidence(evidence)
        assert len(chunks) <= 2


class TestConvenienceFunctions:
    """Tests for window_case_notes and window_patient_evidence."""

    def test_window_case_notes(self, sample_case_note_rows: list) -> None:
        rows = sample_case_note_rows
        chunks = window_case_notes(rows)
        assert isinstance(chunks, list)
        assert len(chunks) >= 1

    def test_window_case_notes_appends_tail_when_forward_pass_omits_last_row(
        self,
        sample_case_note_rows: list,
    ) -> None:
        base = sample_case_note_rows
        long_rows = [
            CaseNoteRow(
                row_id=i,
                las_id=100,
                casenote_date=base[0].casenote_date,
                casenote_type="Note",
                casenote_details="x" * 3000,
            )
            for i in range(15)
        ]
        cfg = WindowConfig(max_chars=5_000, max_chunks=3)
        chunks = window_case_notes(long_rows, config=cfg)
        assert len(chunks) >= 4
        tail = chunks[-1]
        assert "RECENT CASE NOTES (tail" in tail
        assert '"row_id": 14' in tail or '"row_id":14' in tail

    def test_window_patient_evidence(self, sample_patient_evidence) -> None:
        evidence = sample_patient_evidence
        chunks = window_patient_evidence(evidence)
        assert isinstance(chunks, list)
        assert len(chunks) >= 1
