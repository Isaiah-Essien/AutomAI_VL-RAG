"""
Deterministic demo cohort for paper figures when a real evaluation CSV is not bundled.

Produces EvaluationRunRecord rows that mirror the evaluation harness structure
(two windowing variants × many anonymised patient slots). Scores and load
metrics vary deterministically with las_id so plots are reproducible without
external files. Replace with exported cohort statistics when available.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List

from evaluation.result_store import EvaluationRunRecord


def build_demo_evaluation_records(*, n_patients: int = 50) -> List[EvaluationRunRecord]:
    """
    Two variants per patient (windowed vs baseline-style label), 2 * n_patients runs.

    Judge scores are synthetic but deterministic (function of las_id); pipeline
    metrics follow a simple spread so latency/chunk plots resemble batch exports.
    """
    ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    out: List[EvaluationRunRecord] = []
    for las_id in range(1, n_patients + 1):
        base_rows = 45 + (las_id * 13) % 155
        chunks = max(1, min(16, base_rows // 25 + (las_id % 3)))
        ev_groups = max(3, min(24, chunks + (las_id % 5)))
        total_s = 8.0 + (las_id % 17) * 0.35 + base_rows / 200.0
        llm_s = total_s * 0.88
        ctx_s = max(0.05, total_s - llm_s)

        for variant_name, windowing in (
            ("deploy_windowed", True),
            ("baseline_single_chunk", False),
        ):
            # Deterministic 1–10 scores (no randomness; not reported as clinical truth).
            vbit = 1 if windowing else 0
            r = 5 + (las_id + vbit) % 5
            u = 5 + (las_id * 3 + (1 if windowing else 0)) % 5
            f = 5 + (las_id + 2 * int(windowing)) % 5
            c = 5 + (las_id + 7) % 5

            out.append(
                EvaluationRunRecord(
                    run_id=f"demo-{las_id}-{variant_name}",
                    run_timestamp=ts,
                    las_id=las_id,
                    variant_name=variant_name,
                    windowing_enabled=windowing,
                    narrative="[demo narrative omitted for figure generation]",
                    model_used="meta/llama-4-maverick",
                    total_seconds=round(total_s, 3),
                    llm_seconds=round(llm_s, 3),
                    context_seconds=round(ctx_s, 3),
                    source_rows=base_rows,
                    evidence_groups=ev_groups,
                    chunks_used=1 if not windowing else chunks,
                    output_chars=1200 + las_id * 17,
                    chars_per_second=80.0,
                    error=None,
                    score_readability=r,
                    score_understandability=u,
                    score_factual_credibility=f,
                    score_citation_quality=c,
                    quality_rationale="demo",
                    quality_judge_model="demo-judge",
                    quality_judge_response="{}",
                    quality_error=None,
                )
            )
    return out
