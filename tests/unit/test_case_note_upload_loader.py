"""Unit tests for CaseNoteUploadLoader validation (no temp file on success path)."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.services.case_note_upload_loader import CaseNoteUploadLoader


class _FakeIngestion:
    """Minimal stub; loader should fail before calling ingestion on bad input."""

    def load_case_notes_from_file(self, _path: str):
        return []

    def group_by_patient(self, rows):
        return {}


def test_rejects_empty_filename() -> None:
    with pytest.raises(HTTPException) as exc:
        CaseNoteUploadLoader.patient_rows_for_las(
            ingestion=_FakeIngestion(),
            filename="",
            file_bytes=b"x",
            las_id=1,
        )
    assert exc.value.status_code == 400


def test_rejects_bad_suffix() -> None:
    with pytest.raises(HTTPException) as exc:
        CaseNoteUploadLoader.patient_rows_for_las(
            ingestion=_FakeIngestion(),
            filename="notes.txt",
            file_bytes=b"x",
            las_id=1,
        )
    assert exc.value.status_code == 400


def test_rejects_empty_bytes() -> None:
    with pytest.raises(HTTPException) as exc:
        CaseNoteUploadLoader.patient_rows_for_las(
            ingestion=_FakeIngestion(),
            filename="n.csv",
            file_bytes=b"",
            las_id=1,
        )
    assert exc.value.status_code == 400
