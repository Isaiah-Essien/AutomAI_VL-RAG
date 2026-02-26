from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.api.deps import summary_service_dep
from app.core.models import GenerateSummaryResponse
from app.services.summary_service import SummaryService

router = APIRouter(tags=["summary"])


@router.post("/summary", response_model=GenerateSummaryResponse)
async def generate_summary(
    las_id: int = Form(...),
    file: UploadFile = File(...),
    summary_service: SummaryService = Depends(summary_service_dep),
) -> GenerateSummaryResponse:
    """
    Generate a long-term narrative summary for a single LAS ID.

    Expects multipart/form-data:
    - las_id (form field)
    - file (uploaded .xlsx encrypted OR .csv redacted)

    The narrative is produced by the LLM and returned without inline citations.
    Evidence is grouped into short labels (2–3 words), derived from cited source
    rows (DNI-first), and each label contains a list of row references.
    """
    contents = await file.read()
    return summary_service.generate_from_upload(
        las_id=las_id,
        filename=file.filename or "",
        file_bytes=contents,
    )