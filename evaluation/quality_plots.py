"""
Seaborn figures for standard quality metrics (1–10) by variant.

Aggregates **all** scorable runs per variant (cumulative across patients), not per-patient series.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import List

from evaluation.evaluation_metrics import STANDARD_QUALITY_METRICS
from evaluation.result_store import EvaluationRunRecord


def _records_with_scores(
    records: List[EvaluationRunRecord],
) -> List[EvaluationRunRecord]:
    """Rows with successful summary and at least one quality score (no quality_error)."""
    out: List[EvaluationRunRecord] = []
    for r in records:
        if r.error or r.quality_error:
            continue
        if r.score_readability is None:
            continue
        out.append(r)
    return out


class QualityMetricsPlotter:
    """
    Saves standard quality metric plots next to evaluation CSVs.

    Output files:
        quality_metrics_dashboard.png — 2×2 subplots (mean + CI by variant)
        quality_metric_readability.png — seaborn bar with uncertainty
        (and one file per remaining metric)
    """

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = Path(output_dir)

    def plot_all(self, records: List[EvaluationRunRecord]) -> List[Path]:
        """
        Generate dashboard and per-metric bar charts.

        Returns:
            Paths to saved PNG files (empty if matplotlib/seaborn missing or no scorable rows).
        """
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
            import seaborn as sns
        except ImportError:
            return []

        valid = _records_with_scores(records)
        if not valid:
            return []

        self._output_dir.mkdir(parents=True, exist_ok=True)
        paths: List[Path] = []
        sns.set_theme(style="whitegrid", context="paper")

        paths.extend(self._plot_dashboard(plt, pd, sns, valid))
        paths.extend(self._plot_each_metric(plt, pd, sns, valid))

        return paths

    def _plot_dashboard(
        self,
        plt,
        pd,
        sns,
        valid: List[EvaluationRunRecord],
    ) -> List[Path]:
        """One figure with four subplots (mean score by variant, cumulative)."""
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        axes_flat = axes.flatten()
        for ax, spec in zip(axes_flat, STANDARD_QUALITY_METRICS, strict=True):
            rows = []
            for r in valid:
                v = getattr(r, spec.csv_column, None)
                if v is None:
                    continue
                rows.append({"variant": r.variant_name, "score": float(v)})
            if not rows:
                continue
            df = pd.DataFrame(rows)
            sns.barplot(data=df, x="variant", y="score", ax=ax, errorbar=("ci", 95), capsize=0.06, color="#2c5282")
            ax.set_ylim(0, 10.5)
            ax.set_ylabel("Score (1–10)")
            ax.set_title(spec.plot_title)
            ax.tick_params(axis="x", rotation=35)
        fig.suptitle("Quality metrics (LLM judge) — cumulative mean ± 95% CI by variant", fontsize=12)
        fig.tight_layout()
        out = self._output_dir / "quality_metrics_dashboard.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return [out]

    def _plot_each_metric(
        self,
        plt,
        pd,
        sns,
        valid: List[EvaluationRunRecord],
    ) -> List[Path]:
        """One seaborn bar chart per metric (cumulative)."""
        paths: List[Path] = []
        for spec in STANDARD_QUALITY_METRICS:
            rows = []
            for r in valid:
                v = getattr(r, spec.csv_column, None)
                if v is None:
                    continue
                rows.append({"variant": r.variant_name, "score": float(v)})
            if not rows:
                continue
            df = pd.DataFrame(rows)
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(data=df, x="variant", y="score", ax=ax, errorbar=("ci", 95), capsize=0.06, color="#276749")
            ax.set_ylim(0, 10.5)
            ax.set_ylabel("Score (1–10)")
            ax.set_title(f"{spec.plot_title} (cumulative by variant)")
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            fname = f"quality_metric_{spec.csv_column.replace('score_', '')}.png"
            out = self._output_dir / fname
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            paths.append(out)
        return paths
