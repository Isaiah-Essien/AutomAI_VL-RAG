"""Pandas frames for cumulative evaluation plots (all LAS × variants pooled)."""
from __future__ import annotations

import re
from typing import List

import pandas as pd

from app.core.stopwords import LABEL_STOPWORDS
from evaluation.evaluation_metrics import STANDARD_QUALITY_METRICS
from evaluation.result_store import EvaluationRunRecord


def successful_records(records: List[EvaluationRunRecord]) -> List[EvaluationRunRecord]:
    """Runs without pipeline error."""
    return [r for r in records if not r.error]


def records_to_latency_frame(records: List[EvaluationRunRecord]) -> pd.DataFrame:
    """Per-run latency and chunk counts for seaborn."""
    rows = []
    for r in successful_records(records):
        rows.append(
            {
                "variant": r.variant_name,
                "las_id": r.las_id,
                "total_seconds": r.total_seconds,
                "llm_seconds": r.llm_seconds,
                "chunks_used": r.chunks_used,
            }
        )
    return pd.DataFrame(rows)


def records_to_quality_long_frame(records: List[EvaluationRunRecord]) -> pd.DataFrame:
    """One row per (run, metric) for boxen / heatmap."""
    rows = []
    for r in successful_records(records):
        if r.quality_error:
            continue
        for spec in STANDARD_QUALITY_METRICS:
            v = getattr(r, spec.csv_column, None)
            if v is None:
                continue
            rows.append(
                {
                    "variant": r.variant_name,
                    "las_id": r.las_id,
                    "metric": spec.short_label,
                    "score": float(v),
                }
            )
    return pd.DataFrame(rows)


def pooled_narrative_text(records: List[EvaluationRunRecord]) -> str:
    """Concatenate all successful narratives for word-cloud analysis."""
    parts: List[str] = []
    for r in successful_records(records):
        if r.narrative and r.narrative.strip():
            parts.append(r.narrative.strip())
    return " ".join(parts)


def tokenize_for_wordcloud(text: str) -> str:
    """Lowercase alphanumeric tokens; drop stopwords and very short tokens."""
    words = re.findall(r"[a-zA-Z][a-zA-Z\-']{2,}", text.lower())
    stop = LABEL_STOPWORDS
    return " ".join(w for w in words if w not in stop)
