"""Unit tests for evaluation success-record construction and mandatory judge."""
from __future__ import annotations

from unittest.mock import MagicMock

from app.core.models import (
    ClientLivingStatus,
    GenerateSummaryResponse,
    PatientDemographics,
    SummaryPayload,
    SummaryPipelineMetrics,
    SummaryTimings,
)

from evaluation.experiment_config import WindowingVariant
from evaluation.quality_scorer import JudgeScoringResult
from evaluation.quality_scores import StandardQualityScores
from evaluation.run_record_builder import build_success_record
from evaluation.standard_quality_rubric import STANDARD_QUALITY_RUBRIC_VERSION


def _minimal_response() -> GenerateSummaryResponse:
    return GenerateSummaryResponse(
        demographics=PatientDemographics(las_id=42),
        living_status=ClientLivingStatus.alive,
        timings=SummaryTimings(
            context_seconds=0.5,
            llm_seconds=1.5,
            total_seconds=2.0,
        ),
        pipeline_metrics=SummaryPipelineMetrics(
            source_case_note_rows=5,
            narrative_evidence_groups=1,
            llm_context_chunks_used=1,
        ),
        summary=SummaryPayload(narrative="Summary text for evaluation.", model_used="test-model"),
        evidence=[],
    )


class TestBuildSuccessRecord:
    """Tests for build_success_record with a judge."""

    def test_maps_judge_scores_to_record(self) -> None:
        judge = MagicMock()
        judge.judge_model = "judge-model-id"
        raw_json = '{"readability":8,"understandability":7,"factual_credibility":9,"citation_quality":6,"rationale_brief":"Solid narrative."}'
        judge.score.return_value = JudgeScoringResult(
            scores=StandardQualityScores(
                rubric_version=STANDARD_QUALITY_RUBRIC_VERSION,
                readability=8,
                understandability=7,
                factual_credibility=9,
                citation_quality=6,
                rationale_brief="Solid narrative.",
            ),
            raw_model_text=raw_json,
        )
        variant = WindowingVariant(name="baseline_no_windowing", enabled=False)
        rec = build_success_record(
            run_id="r1",
            timestamp="2025-01-01T00:00:00Z",
            las_id=42,
            variant=variant,
            response=_minimal_response(),
            judge=judge,
        )
        judge.score.assert_called_once()
        assert rec.error is None
        assert rec.quality_error is None
        assert rec.score_readability == 8
        assert rec.score_understandability == 7
        assert rec.score_factual_credibility == 9
        assert rec.score_citation_quality == 6
        assert rec.quality_rationale == "Solid narrative."
        assert rec.quality_judge_model == "judge-model-id"
        assert rec.quality_judge_response == raw_json

    def test_quality_error_when_judge_raises(self) -> None:
        judge = MagicMock()
        judge.judge_model = "judge-model-id"
        judge.score.side_effect = RuntimeError("API unavailable")

        variant = WindowingVariant(name="baseline_no_windowing", enabled=False)
        rec = build_success_record(
            run_id="r1",
            timestamp="2025-01-01T00:00:00Z",
            las_id=42,
            variant=variant,
            response=_minimal_response(),
            judge=judge,
        )
        assert rec.error is None
        assert rec.quality_error == "API unavailable"
        assert rec.score_readability is None
        assert rec.quality_rationale is None
