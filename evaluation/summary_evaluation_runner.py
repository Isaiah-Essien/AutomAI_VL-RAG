"""
Evaluation runner for comparing baseline vs windowed summary generation.

Uses the production SummaryService with variant-specific settings.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from app.core.evidence_retriever import EvidenceRetriever
from app.integrations.langfuse_integration import build_langfuse_clients
from app.services.dni_catalog import DniCatalog
from app.services.ingestion_service import IngestionService
from app.services.llm_service import LlmService
from app.services.summary_service import SummaryService
from app.services.turso_repository import TursoRepository
from app.utils.config import Settings, WindowingSettings
from app.utils.decryptor import ExcelDecryptor

from evaluation.experiment_config import (
    EvaluationExperimentConfig,
    WindowingVariant,
    default_windowing_variants,
)
from evaluation.quality_scorer import StandardQualityScorer
from evaluation.result_store import EvaluationRunRecord, EvaluationResultStore
from evaluation.run_record_builder import build_success_record
from evaluation.standard_quality_rubric import STANDARD_QUALITY_RUBRIC_VERSION


@dataclass
class SummaryEvaluationRunner:
    """
    Runs evaluation experiments comparing baseline vs windowed configurations.

    For each (las_id, variant) pair, builds SummaryService with variant
    settings and generates a summary, then persists results.
    """

    def __init__(
        self,
        base_settings: Settings,
        turso_repo: TursoRepository,
        output_dir: Path,
        judge: Optional[StandardQualityScorer] = None,
    ) -> None:
        """
        Args:
            judge: Optional injected judge (e.g. tests). If omitted, a
                StandardQualityScorer is created from ``base_settings``.
        """
        self._base_settings = base_settings
        self._turso_repo = turso_repo
        self._output_dir = Path(output_dir)
        self._judge = judge

    def _settings_for_variant(self, variant: WindowingVariant) -> Settings:
        """Build Settings with the given windowing variant."""
        windowing = WindowingSettings(
            enabled=variant.enabled,
            max_chars_per_chunk=variant.max_chars_per_chunk,
            overlap_chars=variant.overlap_chars,
            max_llm_chunks=variant.max_llm_chunks,
            include_raw_case_notes=variant.include_raw_case_notes,
            hard_max_event_chars=self._base_settings.windowing.hard_max_event_chars,
            max_detail_chars_per_event=self._base_settings.windowing.max_detail_chars_per_event,
        )
        return replace(self._base_settings, windowing=windowing)

    def _build_summary_service(self, settings: Settings) -> SummaryService:
        """Build SummaryService with the given settings."""
        decryptor = ExcelDecryptor(settings=settings)
        ingestion = IngestionService(decryptor=decryptor)
        dni_catalog = DniCatalog.from_repo(self._turso_repo)
        retriever = EvidenceRetriever(
            dni_catalog=dni_catalog,
            max_rows_per_dni_event=settings.retriever.max_rows_per_dni_event,
            snippet_char_limit=settings.retriever.snippet_char_limit,
            recent_context_rows=settings.retriever.recent_context_rows,
        )
        prompt_client, observer = build_langfuse_clients(settings.langfuse)
        llm = LlmService(settings=settings, generation_observer=observer)
        return SummaryService(
            ingestion=ingestion,
            retriever=retriever,
            llm=llm,
            turso_repo=self._turso_repo,
            settings=settings,
            langfuse_prompt_client=prompt_client,
        )

    def run_single(
        self,
        las_id: int,
        variant: WindowingVariant,
        *,
        judge: StandardQualityScorer,
    ) -> EvaluationRunRecord:
        """
        Run summary generation for one las_id with one variant.

        Returns:
            EvaluationRunRecord with result or error.
        """
        run_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            settings = self._settings_for_variant(variant)
            service = self._build_summary_service(settings)
            response = service.generate_from_db(las_id=las_id)

            return build_success_record(
                run_id=run_id,
                timestamp=timestamp,
                las_id=las_id,
                variant=variant,
                response=response,
                judge=judge,
            )
        except Exception as exc:
            return EvaluationRunRecord(
                run_id=run_id,
                run_timestamp=timestamp,
                las_id=las_id,
                variant_name=variant.name,
                windowing_enabled=variant.enabled,
                narrative="",
                model_used="",
                total_seconds=0.0,
                llm_seconds=0.0,
                context_seconds=0.0,
                source_rows=0,
                evidence_groups=0,
                chunks_used=0,
                output_chars=0,
                chars_per_second=None,
                error=str(exc),
            )

    def run_experiment(
        self,
        config: Optional[EvaluationExperimentConfig] = None,
        variants: Optional[List[WindowingVariant]] = None,
        las_ids: Optional[List[int]] = None,
        run_name: Optional[str] = None,
    ) -> Path:
        """
        Run a full evaluation experiment.

        Every successful summary is scored by the mandatory LLM judge (standard rubric).

        Uses config if provided; otherwise uses variants + las_ids + run_name.

        Returns:
            Path to the saved CSV file.
        """
        if config:
            run_name = config.run_name
            las_ids = config.las_ids
            variants = config.variants
        else:
            run_name = run_name or "evaluation_run"
            variants = variants or default_windowing_variants()

        if not las_ids:
            raise ValueError("las_ids must be provided (via config or directly).")

        judge = self._judge or StandardQualityScorer(self._base_settings)

        records: List[EvaluationRunRecord] = []
        for las_id in las_ids:
            for variant in variants:
                rec = self.run_single(las_id=las_id, variant=variant, judge=judge)
                records.append(rec)

        store = EvaluationResultStore(self._output_dir)
        metadata = {
            "variants": [v.name for v in variants],
            "las_ids": las_ids,
            "standard_quality_rubric": STANDARD_QUALITY_RUBRIC_VERSION,
        }
        return store.save_run(run_name=run_name, records=records, metadata=metadata)
