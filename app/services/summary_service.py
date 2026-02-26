from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List

from fastapi import HTTPException, status

from app.core.evidence_retriever import EvidenceRetriever
from app.core.models import (
    CaseNoteRow,
    EvidenceCategory,
    GenerateSummaryResponse,
    NarrativeEvidenceGroup,
    PatientEvidence,
    SummaryPayload,
)
from app.core.narrative_evidence import build_grouped_narrative_evidence, strip_inline_citations
from app.prompts.redcar_prompt_v1 import RedcarPromptV1
from app.services.ingestion_service import IngestionService
from app.services.llm_service import LlmService


class SummaryService:
    """
    Application service for generating a long-term summary and sentence-aligned evidence.

    Responsibilities:
    - Ingest uploaded file into rows
    - Retrieve deterministic evidence for the patient
    - Call the LLM (primary+fallback handled by LlmService)
    - Enforce narrative length policy (one retry)
    - Build sentence-aligned evidence snippets from narrative sentences and cited rows
    - Return a clean API response payload
    """

    def __init__(
        self,
        *,
        ingestion: IngestionService,
        retriever: EvidenceRetriever,
        llm: LlmService,
    ) -> None:
        self._ingestion = ingestion
        self._retriever = retriever
        self._llm = llm

    @staticmethod
    def _word_count(text: str) -> int:
        return len([w for w in (text or "").split() if w])

    @staticmethod
    def _build_row_index(rows: List[CaseNoteRow]) -> Dict[int, CaseNoteRow]:
        return {r.row_id: r for r in rows}

    @staticmethod
    def _build_dni_row_map(patient_evidence: PatientEvidence) -> Dict[int, str]:
        """
        Map row_id -> DNI event type for rows matched as DNI evidence.

        If a row_id appears in multiple DNI matches, the first match wins.
        """
        row_to_dni: Dict[int, str] = {}
        for item in patient_evidence.key_evidence:
            if item.category != EvidenceCategory.dni_event:
                continue
            if not item.dni_event_type:
                continue
            for c in item.citations:
                if c.row_id not in row_to_dni:
                    row_to_dni[c.row_id] = item.dni_event_type
        return row_to_dni

    def generate_from_upload(
        self,
        *,
        las_id: int,
        filename: str,
        file_bytes: bytes,
    ) -> GenerateSummaryResponse:
        """Generate summary + sentence-aligned evidence for `las_id` from uploaded file bytes."""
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

        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)

            with open(tmp_path, "wb") as f:
                f.write(file_bytes)

            rows = self._ingestion.load_case_notes_from_file(tmp_path)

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

        grouped = self._ingestion.group_by_patient(rows)
        patient_rows = grouped.get(las_id)
        if not patient_rows:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No case notes found for LAS ID: {las_id}",
            )

        row_index = self._build_row_index(rows)

        patient_evidence = self._retriever.build_patient_evidence(patient_rows)
        prompt = RedcarPromptV1.build(patient_evidence)

        llm_seconds_total = 0.0

        t0 = time.perf_counter()
        narrative_with_citations, model_used = self._llm.generate_text(prompt=prompt)
        llm_seconds_total += (time.perf_counter() - t0)

        wc = self._word_count(narrative_with_citations)
        if wc < 150 or wc > 220:
            retry_prompt = (
                prompt
                + f"\n\nIMPORTANT: Your previous answer was {wc} words. "
                  "Rewrite the narrative to be between 150 and 220 words while keeping the same facts and citations."
            )
            t1 = time.perf_counter()
            narrative_with_citations, model_used = self._llm.generate_text(prompt=retry_prompt)
            llm_seconds_total += (time.perf_counter() - t1)

        dni_row_map = self._build_dni_row_map(patient_evidence)

        evidence: List[NarrativeEvidenceGroup] = build_grouped_narrative_evidence(
            narrative_with_citations=narrative_with_citations,
            row_index=row_index,
            dni_row_map=dni_row_map,
        )

        narrative_clean = strip_inline_citations(narrative_with_citations)

        # Round for stable API output (frontend-friendly), without losing meaning.
        llm_seconds_total = round(llm_seconds_total, 3)

        return GenerateSummaryResponse(
            demographics=patient_evidence.demographics,
            llm_response_time_s=llm_seconds_total,
            summary=SummaryPayload(
                narrative=narrative_clean,
                model_used=model_used,
            ),
            evidence=evidence,
        )