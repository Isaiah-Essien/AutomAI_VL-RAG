from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from app.core.evidence_retriever import EvidenceRetriever
from app.core.living_status_resolver import ClientLivingStatusResolver
from app.core.models import (
    CaseNoteRow,
    GenerateSummaryResponse,
    PatientEvidence,
    SummaryPayload,
    SummaryPipelineMetrics,
    SummaryTimings,
)
from app.core.narrative_evidence import build_grouped_narrative_evidence
from app.services.dni_catalog import DniCatalog
from app.utils.config import Settings

from evaluation.llm_clients import ConfigurableLlmClient
from evaluation.models import EvaluationBatchConfig, SummaryGenerationResult
from evaluation.prompting import EvaluationPromptBuilder


@dataclass(frozen=True)
class EvaluationBatchFactory:
    """Construct the three supported evaluation batches."""

    settings: Settings

    def create_default_batches(self) -> List[EvaluationBatchConfig]:
        """Return exactly three batches using only parameters already present in the codebase."""
        baseline = EvaluationBatchConfig(
            name="baseline_current_codepath",
            model=self.settings.llm.primary_model,
            temperature=0.2,
            max_output_tokens=self.settings.llm.max_output_tokens,
            request_timeout_seconds=self.settings.llm.primary_timeout_seconds,
            retriever_max_rows_per_dni_event=self.settings.retriever.max_rows_per_dni_event,
            retriever_snippet_char_limit=self.settings.retriever.snippet_char_limit,
            retriever_recent_context_rows=self.settings.retriever.recent_context_rows,
            evaluation_model=self.settings.llm.fallback_model,
            evaluation_temperature=0.0,
            evaluation_max_output_tokens=300,
            evaluation_timeout_seconds=self.settings.llm.fallback_timeout_seconds,
        )
        lower_temperature = EvaluationBatchConfig(
            name="fallback_temp_0_1",
            model=self.settings.llm.fallback_model,
            temperature=0.1,
            max_output_tokens=self.settings.llm.max_output_tokens,
            request_timeout_seconds=self.settings.llm.fallback_timeout_seconds,
            retriever_max_rows_per_dni_event=self.settings.retriever.max_rows_per_dni_event,
            retriever_snippet_char_limit=self.settings.retriever.snippet_char_limit,
            retriever_recent_context_rows=self.settings.retriever.recent_context_rows,
            evaluation_model=self.settings.llm.primary_model,
            evaluation_temperature=0.0,
            evaluation_max_output_tokens=300,
            evaluation_timeout_seconds=self.settings.llm.primary_timeout_seconds,
        )
        higher_temperature = EvaluationBatchConfig(
            name="primary_temp_0_5",
            model=self.settings.llm.primary_model,
            temperature=0.5,
            max_output_tokens=self.settings.llm.max_output_tokens,
            request_timeout_seconds=self.settings.llm.primary_timeout_seconds,
            retriever_max_rows_per_dni_event=self.settings.retriever.max_rows_per_dni_event,
            retriever_snippet_char_limit=self.settings.retriever.snippet_char_limit,
            retriever_recent_context_rows=self.settings.retriever.recent_context_rows,
            evaluation_model=self.settings.llm.fallback_model,
            evaluation_temperature=0.0,
            evaluation_max_output_tokens=300,
            evaluation_timeout_seconds=self.settings.llm.fallback_timeout_seconds,
        )
        return [baseline, lower_temperature, higher_temperature]


@dataclass(frozen=True)
class EvaluationSummaryGenerator:
    """Generate summaries for one patient under different batch settings."""

    settings: Settings
    dni_catalog: DniCatalog

    def generate(
        self,
        *,
        patient_id: int,
        patient_rows: Sequence[CaseNoteRow],
        batch: EvaluationBatchConfig,
        llm_client: ConfigurableLlmClient,
        prompt_builder: EvaluationPromptBuilder,
    ) -> GenerateSummaryResponse:
        """Generate one summary response using only existing codebase knobs."""
        total_start = time.perf_counter()
        context_start = time.perf_counter()

        retriever = EvidenceRetriever(
            dni_catalog=self.dni_catalog,
            max_rows_per_dni_event=batch.retriever_max_rows_per_dni_event,
            snippet_char_limit=batch.retriever_snippet_char_limit,
            recent_context_rows=batch.retriever_recent_context_rows,
            guide_terms_by_table={},
        )
        patient_evidence = retriever.build_patient_evidence(patient_rows)
        prompt = prompt_builder.build_generation_prompt(
            evidence=patient_evidence,
            batch=batch,
        )
        context_seconds = time.perf_counter() - context_start

        llm_seconds = 0.0

        llm_start = time.perf_counter()
        narrative_with_citations, model_used = llm_client.generate_text(
            prompt=prompt,
            model=batch.model,
            temperature=batch.temperature,
            max_output_tokens=batch.max_output_tokens,
            timeout_seconds=batch.request_timeout_seconds,
        )
        llm_seconds += time.perf_counter() - llm_start

        word_count = self._word_count(narrative_with_citations)
        if word_count < 150 or word_count > 220:
            retry_prompt = (
                f"{prompt}\n\n"
                f"IMPORTANT: Your previous answer was {word_count} words. "
                "Rewrite the narrative to be between 150 and 220 words while keeping the same facts and citations."
            )
            retry_start = time.perf_counter()
            narrative_with_citations, model_used = llm_client.generate_text(
                prompt=retry_prompt,
                model=batch.model,
                temperature=batch.temperature,
                max_output_tokens=batch.max_output_tokens,
                timeout_seconds=batch.request_timeout_seconds,
            )
            llm_seconds += time.perf_counter() - retry_start

        evidence_groups = build_grouped_narrative_evidence(
            narrative_with_citations=narrative_with_citations,
            row_index=self._build_row_index(patient_rows),
            dni_row_map=self._build_dni_row_map(patient_evidence),
            snippet_max_chars=batch.retriever_snippet_char_limit,
        )
        total_seconds = time.perf_counter() - total_start

        timings = SummaryTimings(
            total_seconds=round(total_seconds, 3),
            llm_seconds=round(llm_seconds, 3),
            context_seconds=round(context_seconds, 3),
        )
        living = ClientLivingStatusResolver.from_case_note_rows(patient_rows)
        pipeline_metrics = SummaryPipelineMetrics(
            source_case_note_rows=len(patient_rows),
            llm_context_chunks_used=1,
            narrative_evidence_groups=len(evidence_groups),
        )

        return GenerateSummaryResponse(
            demographics=patient_evidence.demographics,
            living_status=living,
            timings=timings,
            pipeline_metrics=pipeline_metrics,
            summary=SummaryPayload(
                narrative=narrative_with_citations,
                model_used=model_used,
            ),
            evidence=evidence_groups,
        )

    @staticmethod
    def _word_count(text: str) -> int:
        """Count words in a generated summary."""
        return len([word for word in (text or "").split() if word])

    @staticmethod
    def _build_row_index(rows: Sequence[CaseNoteRow]) -> dict[int, CaseNoteRow]:
        """Build a row index keyed by row id."""
        return {row.row_id: row for row in rows}

    @staticmethod
    def _build_dni_row_map(patient_evidence: PatientEvidence) -> dict[int, str]:
        """Map row ids back to DNI event types where applicable."""
        row_to_dni: dict[int, str] = {}
        for item in patient_evidence.key_evidence:
            if item.dni_event_type is None:
                continue
            for citation in item.citations:
                row_to_dni.setdefault(citation.row_id, item.dni_event_type)
        return row_to_dni


@dataclass(frozen=True)
class EvaluationReviewer:
    """Second-pass evaluator that summarizes the quality of each generated output."""

    def review(
        self,
        *,
        patient_id: int,
        batch: EvaluationBatchConfig,
        generated_summary: str,
        llm_client: ConfigurableLlmClient,
        prompt_builder: EvaluationPromptBuilder,
    ) -> tuple[str, str]:
        """Return evaluation text and the model used."""
        evaluation_model = batch.evaluation_model or batch.model
        prompt = prompt_builder.build_evaluation_prompt(
            patient_id=patient_id,
            batch=batch,
            generated_summary=generated_summary,
        )
        return llm_client.generate_text(
            prompt=prompt,
            model=evaluation_model,
            temperature=batch.evaluation_temperature,
            max_output_tokens=batch.evaluation_max_output_tokens,
            timeout_seconds=batch.evaluation_timeout_seconds,
        )


@dataclass(frozen=True)
class EvaluationCsvWriter:
    """Write evaluation results to the requested CSV schema."""

    output_path: Path

    def write(self, results: Iterable[SummaryGenerationResult]) -> Path:
        """Write the CSV file with the required columns."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["Batches", "patient_id", "Output", "LLM summary of the evaluation"],
            )
            writer.writeheader()
            for result in results:
                writer.writerow(
                    {
                        "Batches": result.batch.as_batch_label(),
                        "patient_id": result.patient_id,
                        "Output": result.output,
                        "LLM summary of the evaluation": result.evaluation_summary,
                    }
                )
        return self.output_path