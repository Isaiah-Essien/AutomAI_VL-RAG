from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.api.deps import ingestion_service_dep, require_admin_key, settings_dep, turso_repo_dep
from app.db.session import try_sync
from app.services.ingestion_service import IngestionService
from app.services.turso_repository import TursoRepository
from app.utils.config import Settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dataset"], dependencies=[Depends(require_admin_key)])


@router.post("/dataset/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    ingestion: IngestionService = Depends(ingestion_service_dep),
    repo: TursoRepository = Depends(turso_repo_dep),
    settings: Settings = Depends(settings_dep),
) -> dict:
    """
    Upload dataset once (csv or encrypted xlsx) and persist to Turso.

    Resume behavior:
    - If a dataset with the same filename exists, continue inserting into it.
    - Otherwise create a new dataset.

    Uses embedded replica file (TURSO_LOCAL_DB_PATH) + best-effort sync().
    """
    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is missing.")

    suffix = Path(filename).suffix.lower()
    if suffix not in {".xlsx", ".csv"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .xlsx or .csv files are supported.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

        with open(tmp_path, "wb") as f:
            f.write(contents)

        rows = ingestion.load_case_notes_from_file(tmp_path)
        total_rows = len(rows)

        chunk_size = int(os.getenv("CASE_NOTES_IMPORT_CHUNK_SIZE", "200"))
        sync_every_chunks = int(os.getenv("CASE_NOTES_SYNC_EVERY_CHUNKS", "1"))

        dataset_id = repo.get_most_recent_dataset_for_source(source_filename=filename)
        resume_from_row_id = None

        if dataset_id:
            repo.set_pointer(name="latest", dataset_id=dataset_id)
            resume_from_row_id = repo.get_max_row_id(dataset_id=dataset_id)
        else:
            dataset_id = repo.create_dataset_and_pointer(source_filename=filename, pointer_name="latest")

        try_sync(settings)

        chunks_done = 0

        def on_chunk_committed(total_inserted: int, chunk_inserted: int) -> None:
            nonlocal chunks_done
            _ = total_inserted
            _ = chunk_inserted
            chunks_done += 1
            if chunks_done % sync_every_chunks == 0:
                try_sync(settings)

        inserted = repo.insert_case_notes_chunked(
            dataset_id=dataset_id,
            rows=rows,
            chunk_size=chunk_size,
            on_chunk_committed=on_chunk_committed,
            resume_from_row_id=resume_from_row_id,
        )

        try_sync(settings)

        return {
            "dataset_id": dataset_id,
            "rows_inserted": inserted,
            "total_rows_parsed": total_rows,
            "pointer_updated": "latest",
            "chunk_size": chunk_size,
            "sync_every_chunks": sync_every_chunks,
            "resume_from_row_id": resume_from_row_id,
        }

    except HTTPException:
        raise
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to import dataset: {str(exc)}",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected dataset upload failure for file=%s", filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected server error while importing dataset.",
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


@router.get("/dataset/las-ids")
async def list_distinct_las_ids_for_default_dataset(
    repo: TursoRepository = Depends(turso_repo_dep),
    settings: Settings = Depends(settings_dep),
) -> dict:
    """
    Return every distinct ``las_id`` in ``case_notes`` for the dataset pointed to by
    ``DEFAULT_DATASET_ID`` (same pointer used for POST /summary and /summary/batch).
    """
    pointer_name = settings.default_dataset_id
    dataset_id = repo.get_pointer(name=pointer_name)
    if not dataset_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No dataset selected for pointer '{pointer_name}'. Import a dataset first.",
        )
    las_ids = repo.list_distinct_las_ids(dataset_id=dataset_id)
    return {
        "pointer_name": pointer_name,
        "dataset_id": dataset_id,
        "source": "case_notes",
        "count": len(las_ids),
        "las_ids": las_ids,
    }


@router.get("/dataset/client-las-ids")
async def list_client_table_las_ids(
    repo: TursoRepository = Depends(turso_repo_dep),
) -> dict:
    """
    Return every ``las_id`` stored in the ``clients`` table (rows created/updated by summary generation).

    This is a subset of patients with a persisted narrative; use ``GET /dataset/las-ids`` for all LAS IDs
    that have imported case notes.
    """
    las_ids = repo.list_client_las_ids()
    return {"source": "clients", "count": len(las_ids), "las_ids": las_ids}
