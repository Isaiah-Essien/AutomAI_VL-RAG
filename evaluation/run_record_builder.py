"""
Build EvaluationRunRecord from a successful summary response.

LLM-as-judge quality scoring is mandatory for every successful generation.
"""
from __future__ import annotations

import json
from typing import Optional

from app.core.models import GenerateSummaryResponse

from evaluation.experiment_config import WindowingVariant
from evaluation.quality_scorer import StandardQualityScorer
from evaluation.result_store import EvaluationRunRecord


def build_success_record(
    *,
    run_id: str,
    timestamp: str,
    las_id: int,
    variant: WindowingVariant,
    response: GenerateSummaryResponse,
    judge: StandardQualityScorer,
) -> EvaluationRunRecord:
    """
    Create EvaluationRunRecord after successful generation.

    Always runs the standard quality judge (four 1–10 scores).
    """
    rationale_brief: Optional[str] = None
    judge_model: Optional[str] = None
    quality_error: Optional[str] = None
    quality_judge_response: Optional[str] = None
    sr = su = sf = sc = None
    try:
        evidence_json = json.dumps(
            [e.model_dump(mode="json") for e in response.evidence],
            default=str,
        )
        judged = judge.score(
            narrative=response.summary.narrative,
            evidence_json=evidence_json,
            las_id=las_id,
        )
        scores = judged.scores
        sr = scores.readability
        su = scores.understandability
        sf = scores.factual_credibility
        sc = scores.citation_quality
        rationale_brief = scores.rationale_brief
        judge_model = judge.judge_model
        quality_judge_response = judged.raw_model_text
    except Exception as exc:
        quality_error = str(exc)

    return EvaluationRunRecord(
        run_id=run_id,
        run_timestamp=timestamp,
        las_id=las_id,
        variant_name=variant.name,
        windowing_enabled=variant.enabled,
        narrative=response.summary.narrative,
        model_used=response.summary.model_used,
        total_seconds=response.timings.total_seconds,
        llm_seconds=response.timings.llm_seconds,
        context_seconds=response.timings.context_seconds,
        source_rows=response.pipeline_metrics.source_case_note_rows,
        evidence_groups=response.pipeline_metrics.narrative_evidence_groups,
        chunks_used=response.pipeline_metrics.llm_context_chunks_used,
        output_chars=len(response.summary.narrative),
        chars_per_second=(
            (len(response.summary.narrative) / response.timings.llm_seconds)
            if response.timings.llm_seconds > 0
            else None
        ),
        error=None,
        score_readability=sr,
        score_understandability=su,
        score_factual_credibility=sf,
        score_citation_quality=sc,
        quality_rationale=rationale_brief,
        quality_judge_model=judge_model,
        quality_judge_response=quality_judge_response,
        quality_error=quality_error,
    )
