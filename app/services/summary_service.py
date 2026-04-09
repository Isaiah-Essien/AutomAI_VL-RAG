from __future__ import annotations

import time
from typing import TYPE_CHECKING, Dict, List, Optional

from fastapi import HTTPException, status

if TYPE_CHECKING:
    from app.integrations.langfuse_integration import LangfusePromptClient

from app.core.evidence_retriever import EvidenceRetriever
from app.core.models import (
    CaseNoteRow,
    EvidenceCategory,
    GenerateSummaryResponse,
    NarrativeEvidenceGroup,
    PatientEvidence,
    SummaryPayload,
)
from app.core.living_status_resolver import ClientLivingStatusResolver
from app.core.narrative_evidence import build_grouped_narrative_evidence, strip_inline_citations
from app.core.summary_data_profile import build_summary_data_profile
from app.core.summary_profile_defaults import SummaryProfileThresholds
from app.prompts.redcar_prompt_v1 import RedcarPromptV1
from app.services.case_note_upload_loader import CaseNoteUploadLoader
from app.services.client_summary_persistence import persist_client_summary_if_enabled
from app.services.ingestion_service import IngestionService
from app.services.summary_prompt_windowing import SummaryPromptWindowingBuilder
from app.services.summary_user_prompt_resolver import SummaryUserPromptResolver
from app.services.llm_service import LlmService
from app.services.summary_run_helpers import (
    build_pipeline_metrics,
    build_summary_timings,
    run_artifacts_to_response,
)
from app.services.summary_run_types import SummaryRunArtifacts
from app.services.turso_repository import TursoRepository
from app.utils.config import Settings


class SummaryService:
    """
    Generates a long-term narrative summary and sentence-aligned evidence.

    Modes:
    - generate_from_upload: summarize from uploaded file bytes
    - generate_from_db: summarize from DB using dataset_pointer[DEFAULT_DATASET_ID]
    - generate_many_from_db: summarize up to N LAS IDs in one request

    Successful generations optionally upsert into Turso ``clients`` (see ``PERSIST_CLIENT_SUMMARY_TO_CLIENTS``).
    """

    def __init__(
        self,
        *,
        ingestion: IngestionService,
        retriever: EvidenceRetriever,
        llm: LlmService,
        turso_repo: TursoRepository,
        settings: Settings,
        langfuse_prompt_client: Optional["LangfusePromptClient"] = None,
    ) -> None:
        self._ingestion = ingestion
        self._retriever = retriever
        self._llm = llm
        self._repo = turso_repo
        self._settings = settings
        self._prompt_resolver = SummaryUserPromptResolver(settings, langfuse_prompt_client)

    @staticmethod
    def _word_count(text: str) -> int:
        return len([w for w in (text or "").split() if w])

    @staticmethod
    def _build_row_index(rows: List[CaseNoteRow]) -> Dict[int, CaseNoteRow]:
        return {r.row_id: r for r in rows}

    @staticmethod
    def _build_dni_row_map(patient_evidence: PatientEvidence) -> Dict[int, str]:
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

    def _generate_from_patient_rows(self, *, las_id: int, patient_rows: List[CaseNoteRow]) -> SummaryRunArtifacts:
        total_start = time.perf_counter()
        context_start = time.perf_counter()

        if not patient_rows:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No case notes found for LAS ID: {las_id}",
            )

        row_index = self._build_row_index(patient_rows)
        patient_evidence = self._retriever.build_patient_evidence(patient_rows)
        profile_thresholds = SummaryProfileThresholds(
            long_gap_days=self._settings.summary_profile_long_gap_days,
        )
        data_profile = build_summary_data_profile(patient_rows, thresholds=profile_thresholds)

        prompt_chunks = SummaryPromptWindowingBuilder.build(
            patient_rows=patient_rows,
            patient_evidence=patient_evidence,
            windowing=self._settings.windowing,
        )
        chunks_used = prompt_chunks.chunks_used

        resolved_prompt = self._prompt_resolver.resolve(
            patient_evidence=patient_evidence,
            chunk_texts=prompt_chunks.evidence_chunk_texts,
            raw_case_note_chunk_texts=prompt_chunks.raw_case_note_chunk_texts,
            data_profile=data_profile,
        )

        context_elapsed = time.perf_counter() - context_start

        llm_seconds_total = 0.0

        trace_meta = {
            "las_id": las_id,
            "prompt_source": resolved_prompt.prompt_source,
            "prompt_origin": resolved_prompt.origin,
            "prompt_version": RedcarPromptV1.VERSION,
            "langfuse_prompt_full_identifier": resolved_prompt.langfuse_full_identifier or None,
            "langfuse_prompt_folder": resolved_prompt.langfuse_prompt_folder or None,
            "langfuse_prompt_title": resolved_prompt.langfuse_prompt_title or None,
            "langfuse_prompt_label": resolved_prompt.langfuse_prompt_label or None,
        }
        t0 = time.perf_counter()
        narrative_with_citations, model_used = self._llm.generate_text(
            prompt=resolved_prompt.text,
            trace_name="redcar_long_term_summary",
            trace_metadata=trace_meta,
            langfuse_managed_prompt=resolved_prompt.langfuse_managed_prompt,
        )
        llm_seconds_total += (time.perf_counter() - t0)

        wc = self._word_count(narrative_with_citations)
        min_w, max_w = data_profile.min_words, data_profile.max_words
        if wc < min_w or wc > max_w:
            retry_prompt = (
                resolved_prompt.text
                + f"\n\nIMPORTANT: Your previous answer was {wc} words. "
                f"Rewrite the narrative to be between {min_w} and {max_w} words while keeping the same facts and citations."
            )
            t1 = time.perf_counter()
            retry_meta = {**trace_meta, "attempt": "word_band_retry"}
            narrative_with_citations, model_used = self._llm.generate_text(
                prompt=retry_prompt,
                trace_name="redcar_long_term_summary_retry",
                trace_metadata=retry_meta,
                langfuse_managed_prompt=resolved_prompt.langfuse_managed_prompt,
            )
            llm_seconds_total += (time.perf_counter() - t1)

        dni_row_map = self._build_dni_row_map(patient_evidence)
        narrative_groups: List[NarrativeEvidenceGroup] = build_grouped_narrative_evidence(
            narrative_with_citations=narrative_with_citations,
            row_index=row_index,
            dni_row_map=dni_row_map,
            snippet_max_chars=self._settings.retriever.snippet_char_limit,
        )

        clean_narrative = strip_inline_citations(narrative_with_citations)
        summary = SummaryPayload(
            narrative=clean_narrative,
            model_used=model_used,
            narrative_cited=narrative_with_citations,
        )

        total_elapsed = time.perf_counter() - total_start
        timings = build_summary_timings(
            context_elapsed=context_elapsed,
            llm_elapsed=llm_seconds_total,
            total_elapsed=total_elapsed,
        )
        pipeline_metrics = build_pipeline_metrics(
            source_rows=len(patient_rows),
            chunks_used=chunks_used,
            evidence_groups=len(narrative_groups),
        )
        living_status = ClientLivingStatusResolver.from_case_note_rows(patient_rows)

        return SummaryRunArtifacts(
            patient_evidence=patient_evidence,
            summary=summary,
            evidence=narrative_groups,
            timings=timings,
            living_status=living_status,
            pipeline_metrics=pipeline_metrics,
        )

    def generate_from_upload(
        self,
        *,
        las_id: int,
        filename: str,
        file_bytes: bytes,
    ) -> GenerateSummaryResponse:
        """Summarize from uploaded file bytes."""
        patient_rows = CaseNoteUploadLoader.patient_rows_for_las(
            ingestion=self._ingestion,
            filename=filename,
            file_bytes=file_bytes,
            las_id=las_id,
        )
        run = self._generate_from_patient_rows(las_id=las_id, patient_rows=patient_rows)
        response = run_artifacts_to_response(run)
        persist_client_summary_if_enabled(repo=self._repo, settings=self._settings, response=response)
        return response

    def generate_from_db(self, *, las_id: int) -> GenerateSummaryResponse:
        """
        Summarize from Turso DB.

        Uses dataset_pointer[DEFAULT_DATASET_ID] (default is usually "latest").
        """
        pointer_name = self._settings.default_dataset_id
        resolved_dataset_id = self._repo.get_pointer(name=pointer_name)

        if not resolved_dataset_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"No dataset selected. Import a dataset first, then set pointer '{pointer_name}'. "
                    "Use POST /dataset/upload to import."
                ),
            )

        patient_rows = self._repo.fetch_patient_rows(dataset_id=resolved_dataset_id, las_id=las_id)
        run = self._generate_from_patient_rows(las_id=las_id, patient_rows=patient_rows)
        response = run_artifacts_to_response(run)
        persist_client_summary_if_enabled(repo=self._repo, settings=self._settings, response=response)
        return response

    def generate_many_from_db(
        self,
        *,
        las_ids: List[int],
        max_patients: Optional[int] = None,
    ) -> List[GenerateSummaryResponse]:
        cleaned: List[int] = []
        seen = set()
        for x in las_ids:
            try:
                i = int(x)
            except Exception:
                continue
            if i in seen:
                continue
            cleaned.append(i)
            seen.add(i)
            if max_patients is not None and len(cleaned) >= max_patients:
                break

        if not cleaned:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No valid las_ids provided.")

        out: List[GenerateSummaryResponse] = []
        for las_id in cleaned:
            out.append(self.generate_from_db(las_id=las_id))
        return out