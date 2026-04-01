"""Unit tests for cumulative evaluation DataFrame helpers."""
from __future__ import annotations

from evaluation.research_plot_frames import (
    pooled_narrative_text,
    records_to_latency_frame,
    records_to_quality_long_frame,
    tokenize_for_wordcloud,
)
from evaluation.result_store import EvaluationRunRecord


def _base_record(**overrides: object) -> EvaluationRunRecord:
    defaults: dict = dict(
        run_id="r1",
        run_timestamp="2025-01-01T12:00:00",
        las_id=1,
        variant_name="v1",
        windowing_enabled=False,
        narrative="Patient shows stable condition.",
        model_used="m",
        total_seconds=2.0,
        llm_seconds=1.5,
        context_seconds=0.5,
        source_rows=3,
        evidence_groups=1,
        chunks_used=2,
        output_chars=100,
        chars_per_second=50.0,
        error=None,
        score_readability=7,
        score_understandability=8,
        score_factual_credibility=6,
        score_citation_quality=7,
        quality_error=None,
    )
    defaults.update(overrides)
    return EvaluationRunRecord(**defaults)


class TestResearchPlotFrames:
    """Tests for pooling logic used by seaborn research plots."""

    def test_latency_frame_excludes_failed_runs(self) -> None:
        ok = _base_record(run_id="a", las_id=1)
        bad = _base_record(run_id="b", las_id=2, error="fail", total_seconds=0.0, llm_seconds=0.0)
        df = records_to_latency_frame([ok, bad])
        assert len(df) == 1
        assert int(df["las_id"].iloc[0]) == 1

    def test_quality_long_frame_skips_quality_error_rows(self) -> None:
        ok = _base_record(run_id="a", las_id=1)
        bad = _base_record(run_id="b", las_id=2, quality_error="judge failed")
        df = records_to_quality_long_frame([ok, bad])
        assert df["las_id"].nunique() == 1

    def test_pooled_narrative_concatenates_non_empty(self) -> None:
        a = _base_record(run_id="a", narrative="First sentence here.")
        b = _base_record(run_id="b", las_id=2, narrative="Second sentence there.")
        text = pooled_narrative_text([a, b])
        assert "First sentence" in text and "Second sentence" in text

    def test_tokenize_for_wordcloud_drops_stopwords(self) -> None:
        raw = "The patient was stable and the nurse reviewed the chart."
        out = tokenize_for_wordcloud(raw)
        assert "the" not in out.split()
        assert "patient" in out or "stable" in out
