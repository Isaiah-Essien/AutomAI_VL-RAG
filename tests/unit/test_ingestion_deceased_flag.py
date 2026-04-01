"""Unit tests for ingestion mapping of source deceased flag columns."""
from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd

from app.services.ingestion_service import IngestionService


def test_ingestion_maps_deceased_flag_column_to_case_note_row() -> None:
    """`DECEASED FLAG` should map to `CaseNoteRow.deceased_flag`."""
    df = pd.DataFrame(
        [
            {
                "LAS ID": 10,
                "CASENOTE TYPE": "Email (In)",
                "CASENOTE DATE": "2025-01-20 09:00:00",
                "CASENOTE DETAILS": "Update note",
                "DECEASED FLAG": 1,
            }
        ]
    )
    ingestion = IngestionService(decryptor=MagicMock())
    rows = ingestion._dataframe_to_case_note_rows(df)  # noqa: SLF001
    assert len(rows) == 1
    assert rows[0].deceased_flag is True


def test_ingestion_normalizes_multiple_deceased_flag_spellings() -> None:
    """Alternative headers like `IS DECEASED` should be accepted."""
    df = pd.DataFrame(
        [
            {
                "LAS ID": 11,
                "CASENOTE TYPE": "Email (In)",
                "CASENOTE DATE": "2025-01-20 09:00:00",
                "CASENOTE DETAILS": "Update note",
                "IS DECEASED": "0",
            }
        ]
    )
    ingestion = IngestionService(decryptor=MagicMock())
    rows = ingestion._dataframe_to_case_note_rows(df)  # noqa: SLF001
    assert rows[0].deceased_flag is False


def test_ingestion_maps_other_available_flags() -> None:
    """`CONSIDERED DISABLED` and `LIVES ALONE FLAG` should map to booleans."""
    df = pd.DataFrame(
        [
            {
                "LAS ID": 12,
                "CASENOTE TYPE": "Email (In)",
                "CASENOTE DATE": "2025-01-20 09:00:00",
                "CASENOTE DETAILS": "Update note",
                "CONSIDERED DISABLED": "1",
                "LIVES ALONE FLAG": "true",
            }
        ]
    )
    ingestion = IngestionService(decryptor=MagicMock())
    rows = ingestion._dataframe_to_case_note_rows(df)  # noqa: SLF001
    assert rows[0].considered_disabled is True
    assert rows[0].lives_alone_flag is True
