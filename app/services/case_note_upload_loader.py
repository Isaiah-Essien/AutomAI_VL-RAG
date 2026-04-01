"""Load ``CaseNoteRow`` lists from uploaded spreadsheet bytes (multipart uploads)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List

from fastapi import HTTPException, status

from app.core.models import CaseNoteRow
from app.services.ingestion_service import IngestionService


class CaseNoteUploadLoader:
    """
    Writes upload bytes to a temp file, ingests rows, and groups by LAS ID.

    Raises:
        HTTPException: Invalid filename, empty file, unsupported suffix, or parse failure.
    """

    @staticmethod
    def patient_rows_for_las(
        *,
        ingestion: IngestionService,
        filename: str,
        file_bytes: bytes,
        las_id: int,
    ) -> List[CaseNoteRow]:
        """
        Parse an uploaded .xlsx/.csv and return rows for ``las_id`` only.

        Args:
            ingestion: Ingestion service (decrypt + parse).
            filename: Original filename (suffix selects parser).
            file_bytes: Raw file body.
            las_id: Target LAS ID.

        Returns:
            Case-note rows for that patient, possibly empty.
        """
        if not filename:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is missing.")

        suffix = Path(filename).suffix.lower()
        if suffix not in {".xlsx", ".csv"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only .xlsx or .csv files are supported.",
            )

        if not file_bytes:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

        tmp_path: str | None = None
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)

            with open(tmp_path, "wb") as f:
                f.write(file_bytes)

            rows = ingestion.load_case_notes_from_file(tmp_path)

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to ingest case notes file: {type(e).__name__}: {str(e)}",
            ) from e
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

        grouped = ingestion.group_by_patient(rows)
        return grouped.get(las_id) or []
