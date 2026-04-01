"""
Cumulative research figures: seaborn + optional wordcloud across all evaluated patients.

Plots are **not** per-patient time series; they aggregate runs (LAS × variant) so you see
distribution and pooled text suitable for papers comparing windowing / generation settings.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")

from evaluation.research_plot_frames import (
    pooled_narrative_text,
    records_to_latency_frame,
    records_to_quality_long_frame,
    tokenize_for_wordcloud,
)
from evaluation.result_store import EvaluationRunRecord


class CumulativeResearchPlotter:
    """
    Seaborn figures aggregated over the full evaluation CSV (all LAS IDs × variants).

    Outputs filenames are stable for scripts and papers.
    """

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = Path(output_dir)

    def plot_all(self, records: List[EvaluationRunRecord]) -> List[Path]:
        """Generate all cumulative figures; skip gracefully if deps or data missing."""
        paths: List[Path] = []
        for name in (
            "plot_latency_violin_by_variant",
            "plot_llm_vs_total_scatter",
            "plot_quality_boxen_by_variant",
            "plot_quality_heatmap",
            "plot_chunks_vs_total_regression",
            "plot_narrative_wordcloud_pooled",
        ):
            p = getattr(self, name)(records)
            if p is not None:
                paths.append(p)
        return paths

    def plot_latency_violin_by_variant(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "cumulative_latency_violin_by_variant.png",
    ) -> Optional[Path]:
        """Distribution of end-to-end latency per variant (all patients pooled)."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            return None

        df = records_to_latency_frame(records)
        if df.empty or df["variant"].nunique() < 1:
            return None

        sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.violinplot(data=df, x="variant", y="total_seconds", ax=ax, inner="box", cut=0)
        ax.set_xlabel("Configuration (variant)")
        ax.set_ylabel("Total seconds (end-to-end)")
        ax.set_title("Cumulative latency distribution by variant (all evaluated patients)")
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        out = self._output_dir / output_filename
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    def plot_llm_vs_total_scatter(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "cumulative_llm_vs_total_seconds.png",
    ) -> Optional[Path]:
        """Relationship between LLM wall time and total request time (pooled)."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            return None

        df = records_to_latency_frame(records)
        if len(df) < 2:
            return None

        sns.set_theme(style="whitegrid", context="paper")
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.scatterplot(data=df, x="llm_seconds", y="total_seconds", hue="variant", style="variant", s=80, ax=ax)
        ax.plot([0, df["llm_seconds"].max()], [0, df["llm_seconds"].max()], "k--", alpha=0.25, label="LLM = total")
        ax.set_title("LLM vs total time (cumulative over patients)")
        ax.set_xlabel("LLM seconds")
        ax.set_ylabel("Total seconds")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        out = self._output_dir / output_filename
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    def plot_quality_boxen_by_variant(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "cumulative_quality_boxen_by_variant.png",
    ) -> Optional[Path]:
        """Distribution of judge scores by variant (all metrics, pooled LAS)."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            return None

        df = records_to_quality_long_frame(records)
        if df.empty:
            return None

        sns.set_theme(style="whitegrid", context="paper")
        fig, ax = plt.subplots(figsize=(11, 6))
        sns.boxenplot(data=df, x="metric", y="score", hue="variant", ax=ax)
        ax.set_ylim(0.5, 10.5)
        ax.set_ylabel("Judge score (1–10)")
        ax.set_xlabel("Quality dimension")
        ax.set_title("Cumulative judge score distributions by variant (all patients)")
        ax.legend(title="Variant", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        out = self._output_dir / output_filename
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    def plot_quality_heatmap(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "cumulative_quality_mean_heatmap.png",
    ) -> Optional[Path]:
        """Mean score heatmap: variants × metrics (cumulative across patients)."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            return None

        df = records_to_quality_long_frame(records)
        if df.empty:
            return None

        pivot = df.pivot_table(values="score", index="variant", columns="metric", aggfunc="mean")
        if pivot.empty:
            return None

        sns.set_theme(style="white", context="paper")
        fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(pivot.index))))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGnBu", vmin=1, vmax=10, ax=ax, cbar_kws={"label": "Mean score"})
        ax.set_title("Mean LLM-judge scores (cumulative: all patients per variant)")
        fig.tight_layout()
        out = self._output_dir / output_filename
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out

    def plot_chunks_vs_total_regression(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "cumulative_chunks_vs_latency_regression.png",
    ) -> Optional[Path]:
        """Regression line: context chunks vs total latency (pooled)."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            return None

        df = records_to_latency_frame(records)
        if len(df) < 3:
            return None

        sns.set_theme(style="whitegrid", context="paper")
        fig = sns.lmplot(
            data=df,
            x="chunks_used",
            y="total_seconds",
            hue="variant",
            height=5,
            aspect=1.2,
            scatter_kws={"alpha": 0.75, "s": 55},
        )
        fig.set_axis_labels("Chunks used (windowing)", "Total seconds")
        fig.fig.suptitle("Chunks vs latency (cumulative; linear fit by variant)", y=1.02)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        out = self._output_dir / output_filename
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close("all")
        return out

    def plot_narrative_wordcloud_pooled(
        self,
        records: List[EvaluationRunRecord],
        output_filename: str = "cumulative_narrative_wordcloud_pooled.png",
    ) -> Optional[Path]:
        """Word cloud from **all** successful narratives concatenated (research overview)."""
        try:
            import matplotlib.pyplot as plt
            from wordcloud import WordCloud
        except ImportError:
            return None

        raw = pooled_narrative_text(records)
        text = tokenize_for_wordcloud(raw)
        if len(text.split()) < 30:
            return None

        wc = WordCloud(
            width=1200,
            height=700,
            background_color="white",
            colormap="viridis",
            max_words=180,
            relative_scaling=0.45,
            min_font_size=8,
        ).generate(text)

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Pooled narrative vocabulary (all evaluated patients & variants)")
        fig.tight_layout()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        out = self._output_dir / output_filename
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out
