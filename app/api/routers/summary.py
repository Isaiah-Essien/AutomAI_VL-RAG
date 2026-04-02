from __future__ import annotations

from typing import Annotated, List, Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile, status

from app.api.deps import require_admin_key, settings_dep, summary_service_dep, turso_repo_dep
from app.api.summary_batch_header_parser import SummaryBatchHeaderParser, merge_batch_request
from app.core.models import GenerateSummaryResponse
from app.services.summary_batch_cap import compute_batch_summary_cap
from app.services.summary_batch_las_resolver import SummaryBatchLasResolver
from app.services.summary_service import SummaryService
from app.services.turso_repository import TursoRepository
from app.utils.config import Settings

PositiveLasId = Annotated[int, Form(..., gt=0)]

router = APIRouter(tags=["summary"], dependencies=[Depends(require_admin_key)])


@router.post(
    "/summary",
    response_model=GenerateSummaryResponse,
    response_model_exclude={"summary": {"narrative_cited"}},
)
async def generate_summary(
    las_id: PositiveLasId,
    file: Optional[UploadFile] = File(default=None),
    summary_service: SummaryService = Depends(summary_service_dep),
) -> GenerateSummaryResponse:
    """
    Generate a long-term narrative summary for a single LAS ID.

    DB mode (default):
      - Send multipart/form-data with las_id only
      - Uses dataset_pointer[DEFAULT_DATASET_ID] (usually 'latest')

    Upload mode (optional):
      - Send multipart/form-data with las_id + file (.xlsx or .csv)
    """
    if file is not None:
        contents = await file.read()
        return summary_service.generate_from_upload(
            las_id=las_id,
            filename=file.filename or "",
            file_bytes=contents,
        )

    return summary_service.generate_from_db(las_id=las_id)


@router.post(
    "/summary/batch",
    response_model=List[GenerateSummaryResponse],
    response_model_exclude={"__all__": {"summary": {"narrative_cited"}}},
)
async def generate_summary_batch(
    summary_service: SummaryService = Depends(summary_service_dep),
    repo: TursoRepository = Depends(turso_repo_dep),
    settings: Settings = Depends(settings_dep),
    x_all_patients: Optional[str] = Header(default=None, alias="X-All-Patients"),
    x_las_ids: Optional[str] = Header(default=None, alias="X-Las-Ids"),
    x_max_patients: Optional[str] = Header(default=None, alias="X-Max-Patients"),
) -> List[GenerateSummaryResponse]:
    """
    Generate summaries for many patients in one request.

    Pass parameters **only** as headers (same style as ``X-Admin-Key``). You must identify **which**
    patients to run: set ``X-All-Patients: true`` (or ``1``, ``yes``, ``all``) and/or
    ``X-Las-Ids: 10,20,30``. Optional ``X-Max-Patients`` caps how many IDs are processed (combined
    with env ``SUMMARY_BATCH_MAX_PATIENTS`` when set). ``X-Max-Patients`` alone is not valid.

    - ``X-All-Patients`` — every LAS ID in the default dataset (union with explicit IDs if both sent)
    - ``X-Las-Ids`` — comma-separated LAS IDs

    Case notes in Turso are not modified. When ``PERSIST_CLIENT_SUMMARY_TO_CLIENTS`` is enabled,
    each generated summary is upserted into the ``clients`` table (including ``narrative_evidence_json``).
    """
    header_req = SummaryBatchHeaderParser.try_build_request(
        x_all_patients=x_all_patients,
        x_las_ids=x_las_ids,
        x_max_patients=x_max_patients,
    )
    try:
        merged = merge_batch_request(from_headers=header_req)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    resolver = SummaryBatchLasResolver(
        repo=repo,
        default_pointer_name=settings.default_dataset_id,
    )
    resolved = resolver.resolve(explicit=merged.las_ids, all_patients=merged.all_patients)

    effective_cap = compute_batch_summary_cap(
        request_max_patients=merged.max_patients,
        server_max_patients=settings.summary_batch_max_patients,
    )

    return summary_service.generate_many_from_db(las_ids=resolved, max_patients=effective_cap)
