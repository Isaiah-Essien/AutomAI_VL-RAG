"""Integration tests for evaluation quality and latency plot generation."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from evaluation.plots import plot_evaluation_results
from evaluation.quality_plots import QualityMetricsPlotter
from evaluation.research_plots import CumulativeResearchPlotter
from evaluation.result_store import EvaluationResultStore, EvaluationRunRecord


def _sample_records() -> list[EvaluationRunRecord]:
    common = dict(
        run_timestamp="2025-01-01T12:00:00",
        las_id=1,
        narrative="Short text.",
        model_used="m1",
        total_seconds=3.0,
        llm_seconds=2.0,
        context_seconds=1.0,
        source_rows=4,
        evidence_groups=1,
        chunks_used=1,
        output_chars=200,
        chars_per_second=100.0,
        error=None,
        quality_error=None,
    )
    return [
        EvaluationRunRecord(
            run_id="r1",
            variant_name="baseline_no_windowing",
            windowing_enabled=False,
            score_readability=7,
            score_understandability=8,
            score_factual_credibility=6,
            score_citation_quality=7,
            **common,
        ),
        EvaluationRunRecord(
            run_id="r2",
            variant_name="windowed",
            windowing_enabled=True,
            score_readability=8,
            score_understandability=7,
            score_factual_credibility=7,
            score_citation_quality=8,
            **common,
        ),
    ]


class TestEvaluationPlots:
    """Ensure plotters write expected PNGs when matplotlib is available."""

    def test_quality_metrics_plotter_writes_dashboard_and_per_metric(self) -> None:
        pytest.importorskip("matplotlib")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = QualityMetricsPlotter(out).plot_all(_sample_records())
            assert paths
            names = {p.name for p in paths}
            assert "quality_metrics_dashboard.png" in names
            assert "quality_metric_readability.png" in names
            assert "quality_metric_understandability.png" in names
            assert "quality_metric_factual_credibility.png" in names
            assert "quality_metric_citation_quality.png" in names
            for p in paths:
                assert p.exists()
                assert p.stat().st_size > 0

    def test_cumulative_research_plotter_writes_core_figures(self) -> None:
        pytest.importorskip("matplotlib")
        pytest.importorskip("seaborn")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = CumulativeResearchPlotter(out).plot_all(_sample_records())
            names = {p.name for p in paths}
            assert "cumulative_latency_violin_by_variant.png" in names
            assert "cumulative_llm_vs_total_seconds.png" in names
            assert "cumulative_quality_boxen_by_variant.png" in names
            assert "cumulative_quality_mean_heatmap.png" in names
            for p in paths:
                assert p.exists()
                assert p.stat().st_size > 0

    def test_plot_evaluation_results_round_trip_csv(self) -> None:
        pytest.importorskip("matplotlib")
        pytest.importorskip("seaborn")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            store = EvaluationResultStore(base)
            csv_path = store.save_run("plot_test", _sample_records())
            paths = plot_evaluation_results(csv_path, output_dir=base)
            assert paths
            assert any(p.name == "latency_by_variant.png" for p in paths)
            assert any(p.name == "quality_metrics_dashboard.png" for p in paths)
            assert any(p.name == "cumulative_latency_violin_by_variant.png" for p in paths)
