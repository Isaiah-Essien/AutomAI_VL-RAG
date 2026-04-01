"""
Standard evaluation metric definitions (CSV columns, plot labels).

Used by result storage, plotting, and reporting so naming stays consistent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, List, Tuple


@dataclass(frozen=True)
class QualityMetricSpec:
    """One LLM-judge dimension (1–10 scale)."""

    csv_column: str
    plot_title: str
    short_label: str


# Order used in dashboards and combined figures.
STANDARD_QUALITY_METRICS: Final[Tuple[QualityMetricSpec, ...]] = (
    QualityMetricSpec("score_readability", "Readability", "Readability"),
    QualityMetricSpec("score_understandability", "Understandability", "Understandability"),
    QualityMetricSpec("score_factual_credibility", "Factual credibility", "Factual"),
    QualityMetricSpec("score_citation_quality", "Citation quality", "Citation"),
)


def quality_metric_columns() -> List[str]:
    """CSV column names for the four quality scores."""
    return [m.csv_column for m in STANDARD_QUALITY_METRICS]
