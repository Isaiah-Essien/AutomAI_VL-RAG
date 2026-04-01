"""Helpers for building summary timings and HTTP responses from run artifacts."""
from __future__ import annotations

from app.core.models import GenerateSummaryResponse, SummaryPipelineMetrics, SummaryTimings
from app.services.summary_run_types import SummaryRunArtifacts


def build_summary_timings(
    *,
    context_elapsed: float,
    llm_elapsed: float,
    total_elapsed: float,
) -> SummaryTimings:
    """Construct slim ``SummaryTimings`` (seconds only)."""
    return SummaryTimings(
        total_seconds=round(total_elapsed, 3),
        llm_seconds=round(llm_elapsed, 3),
        context_seconds=round(context_elapsed, 3),
    )


def build_pipeline_metrics(
    *,
    source_rows: int,
    chunks_used: int,
    evidence_groups: int,
) -> SummaryPipelineMetrics:
    """Counts for the response ``pipeline_metrics`` block (not timings)."""
    return SummaryPipelineMetrics(
        source_case_note_rows=source_rows,
        llm_context_chunks_used=chunks_used,
        narrative_evidence_groups=evidence_groups,
    )


def run_artifacts_to_response(run: SummaryRunArtifacts) -> GenerateSummaryResponse:
    """Map internal run artifacts to the public API response model."""
    return GenerateSummaryResponse(
        demographics=run.patient_evidence.demographics,
        living_status=run.living_status,
        timings=run.timings,
        pipeline_metrics=run.pipeline_metrics,
        summary=run.summary,
        evidence=run.evidence,
    )
