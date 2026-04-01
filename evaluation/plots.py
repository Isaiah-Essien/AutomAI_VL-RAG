"""
Evaluation plotting entry points.

Loads CSV results and writes latency, cumulative research figures, and quality metric PNGs.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import List, Optional

from evaluation.quality_plots import QualityMetricsPlotter
from evaluation.research_plots import CumulativeResearchPlotter
from evaluation.result_store import EvaluationResultStore, EvaluationRunRecord


class LatencyPlotter:
    """Seaborn figures for timing metrics by variant (cumulative across patients)."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = Path(output_dir)

    def plot_latency_by_variant(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "latency_by_variant.png",
    ) -> Optional[Path]:
        """Mean total and LLM seconds by variant with 95% CI (pooled runs per variant)."""
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
            import seaborn as sns
        except ImportError:
            return None

        rows = []
        for r in records:
            if r.error:
                continue
            rows.append({"variant": r.variant_name, "total_seconds": r.total_seconds, "llm_seconds": r.llm_seconds})
        if not rows:
            return None

        df = pd.DataFrame(rows)
        sns.set_theme(style="whitegrid", context="paper")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        sns.barplot(data=df, x="variant", y="total_seconds", ax=ax1, errorbar=("ci", 95), capsize=0.08)
        ax1.set_ylabel("Total seconds")
        ax1.set_xlabel("")
        ax1.set_title("Mean total latency (cumulative)")
        ax1.tick_params(axis="x", rotation=35)

        sns.barplot(data=df, x="variant", y="llm_seconds", ax=ax2, errorbar=("ci", 95), capsize=0.08)
        ax2.set_ylabel("LLM seconds")
        ax2.set_xlabel("")
        ax2.set_title("Mean LLM wall time (cumulative)")
        ax2.tick_params(axis="x", rotation=35)

        fig.suptitle("Latency by variant — pooled across evaluated patients", y=1.02)
        fig.tight_layout()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._output_dir / output_filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path

    def plot_chunks_vs_latency(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "chunks_vs_latency.png",
    ) -> Optional[Path]:
        """Scatter: chunks_used vs total_seconds with hue by variant (seaborn)."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            return None

        valid = [r for r in records if not r.error]
        if not valid:
            return None

        import pandas as pd

        sns.set_theme(style="whitegrid", context="paper")
        fig, ax = plt.subplots(figsize=(7, 5))
        scatter_df = pd.DataFrame(
            [{"chunks": r.chunks_used, "total": r.total_seconds, "variant": r.variant_name} for r in valid]
        )
        sns.scatterplot(data=scatter_df, x="chunks", y="total", hue="variant", style="variant", s=70, ax=ax)
        ax.set_xlabel("Chunks used")
        ax.set_ylabel("Total seconds")
        ax.set_title("Chunks vs latency (cumulative)")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._output_dir / output_filename
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path


def plot_evaluation_results(
    csv_path: Path,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """
    Load evaluation CSV and generate all standard figures.

    Includes latency, chunks, cumulative research plots (violin, heatmap, word cloud, …),
    and quality-metric dashboard plus per-metric bars.
    """
    store = EvaluationResultStore(Path("."))
    records = store.load_records(csv_path)
    plot_dir = Path(output_dir) if output_dir else csv_path.parent

    paths: List[Path] = []
    latency = LatencyPlotter(plot_dir)
    for method_name in ("plot_latency_by_variant", "plot_chunks_vs_latency"):
        p = getattr(latency, method_name)(records)
        if p:
            paths.append(p)

    paths.extend(CumulativeResearchPlotter(plot_dir).plot_all(records))
    paths.extend(QualityMetricsPlotter(plot_dir).plot_all(records))
    return paths
