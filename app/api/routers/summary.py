from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Set

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.evidence_retriever import EvidenceRetriever
from app.core.models import (
    CaseNoteRow,
    Citation,
    GenerateSummaryResponse,
    NarrativeSummary,
)
from app.prompts.redcar_prompt_v1 import RedcarPromptV1
from app.api.deps import (
    evidence_retriever_dep,
    ingestion_service_dep,
    llm_service_dep,
)
from app.services.ingestion_service import IngestionService
from app.services.llm_service import LlmService

router = APIRouter(tags=["summary"])

_CITATION_PATTERN = re.compile(r"\[([^\]]+)\]")


def _extract_row_ids_from_text(text: str) -> List[int]:
    found: List[int] = []
    seen: Set[int] = set()

    for match in _CITATION_PATTERN.finditer(text):
        inside = match.group(1)
        for token in inside.split(","):
            t = token.strip()
            if not t:
                continue
            if t.startswith("r") and t[1:].isdigit():
                rid = int(t[1:])
                if rid not in seen:
                    seen.add(rid)
                    found.append(rid)

    return found


def _word_count(text: str) -> int:
    return len([w for w in re.split(r"\s+", text.strip()) if w])


def _build_citations(row_ids: Sequence[int], row_index: Dict[int, CaseNoteRow]) -> List[Citation]:
    citations: List[Citation] = []
    missing: List[int] = []

    for rid in row_ids:
        row = row_index.get(rid)
        if not row:
            missing.append(rid)
            continue
        citations.append(
            Citation(
                row_id=row.row_id,
                casenote_date=row.casenote_date,
                casenote_type=row.casenote_type,
            )
        )

    if missing:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "Model output cited row_ids that do not exist in the ingested dataset.",
                "missing_row_ids": missing,
            },
        )

    if not citations:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Model output did not include any row_id citations.",
        )

    return citations


def _strip_inline_citations(narrative: str) -> str:
    return _CITATION_PATTERN.sub("", narrative).strip()


@router.post("/summary", response_model=GenerateSummaryResponse)
async def generate_summary(
    las_id: int = Form(...),
    file: UploadFile = File(...),
    ingestion: IngestionService = Depends(ingestion_service_dep),
    retriever: EvidenceRetriever = Depends(evidence_retriever_dep),
    llm: LlmService = Depends(llm_service_dep),
) -> GenerateSummaryResponse:
    """
    Generate a long-term narrative summary for a single LAS ID.

    Expects multipart/form-data:
    - las_id (form field)
    - file (uploaded .xlsx encrypted OR .csv redacted)
    """
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is missing.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".xlsx", ".csv"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .xlsx or .csv files are supported.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    # IMPORTANT (Windows-safe):
    # Write to a temp file path that is CLOSED before ingestion reads it.
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)  # close immediately so other code can open it on Windows

        with open(tmp_path, "wb") as f:
            f.write(contents)

        rows = ingestion.load_case_notes_from_file(tmp_path)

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
                # Don't mask the main error; best-effort cleanup.
                pass

    grouped = ingestion.group_by_patient(rows)
    patient_rows = grouped.get(las_id)
    if not patient_rows:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No case notes found for LAS ID: {las_id}",
        )

    row_index: Dict[int, CaseNoteRow] = {r.row_id: r for r in rows}

    patient_evidence = retriever.build_patient_evidence(patient_rows)
    prompt = RedcarPromptV1.build(patient_evidence)

    narrative_with_citations, model_used = llm.generate_text(prompt=prompt)

    wc = _word_count(narrative_with_citations)
    if wc < 150 or wc > 220:
        retry_prompt = (
            prompt
            + f"\n\nIMPORTANT: Your previous answer was {wc} words. "
              "Rewrite the narrative to be between 150 and 220 words while keeping the same facts and citations."
        )
        narrative_with_citations, model_used = llm.generate_text(prompt=retry_prompt)

    cited_row_ids = _extract_row_ids_from_text(narrative_with_citations)
    citations = _build_citations(cited_row_ids, row_index=row_index)

    summary = NarrativeSummary(
        las_id=las_id,
        narrative=_strip_inline_citations(narrative_with_citations),
        citations=citations,
        model_used=model_used,
    )

    return GenerateSummaryResponse(summary=summary, evidence=patient_evidence)