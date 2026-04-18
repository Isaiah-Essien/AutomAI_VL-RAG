#!/usr/bin/env python3
"""
Run StandardQualityScorer (LLM judge) on every paper evaluation row and write:

  - evaluation_paper_export.csv  (scores + metadata)
  - evaluation_paper_judge_raw.jsonl  (per-row raw judge JSON for audit)

Requires a working .env (see .env.example): AI_GATEWAY_KEY, Turso placeholders, etc.
Loads environment via dotenv then app.utils.config.get_settings.

Usage (from repo root):
  python scripts/run_paper_judge_export.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_CSV = ROOT / "evaluation_paper_export.csv"
OUT_JSONL = ROOT / "evaluation_paper_judge_raw.jsonl"


def main() -> int:
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("Install python-dotenv: pip install python-dotenv", file=sys.stderr)
        return 1

    load_dotenv(ROOT / ".env")

    from app.utils.config import get_settings
    from evaluation.judge_config import DEFAULT_EVALUATION_JUDGE_MODEL
    from evaluation.paper_judge_cases import iter_paper_judge_cases
    from evaluation.quality_scorer import StandardQualityScorer
    from evaluation.standard_quality_rubric import STANDARD_QUALITY_RUBRIC_VERSION

    try:
        settings = get_settings()
    except Exception as exc:
        print(
            "Failed to load settings. Ensure .env has all keys from .env.example "
            f"(AI_GATEWAY_KEY, TURSO_*, DNI_CSV_PATH, etc.).\n{exc}",
            file=sys.stderr,
        )
        return 1

    judge = StandardQualityScorer(settings)
    cases = iter_paper_judge_cases()
    scored_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    rows_out: list[dict[str, object]] = []
    jsonl_lines: list[dict[str, object]] = []

    for idx, case in enumerate(cases):
        print(f"Scoring {case.run_id} ({case.source_ref[:48]}...) ...", flush=True)
        try:
            result = judge.score(
                narrative=case.narrative_for_judge,
                evidence_json=case.evidence_json,
                las_id=case.las_id,
            )
        except Exception as exc:
            print(f"ERROR on {case.run_id}: {exc}", file=sys.stderr)
            return 1
        s = result.scores
        rows_out.append(
            {
                "run_id": case.run_id,
                "source_ref": case.source_ref,
                "model_used": case.model_used,
                "variant_name": case.variant_name,
                "narrative_excerpt": case.narrative_excerpt,
                "score_readability": s.readability,
                "score_understandability": s.understandability,
                "score_factual_credibility": s.factual_credibility,
                "score_citation_quality": s.citation_quality,
                "judge_model": judge.judge_model,
                "rubric_version": STANDARD_QUALITY_RUBRIC_VERSION,
                "scored_at_utc": scored_at,
                "rationale_brief": s.rationale_brief,
            }
        )
        jsonl_lines.append(
            {
                "run_id": case.run_id,
                "judge_model": judge.judge_model,
                "raw_model_text": result.raw_model_text,
            }
        )
        if idx < len(cases) - 1:
            time.sleep(0.8)

    fieldnames = [
        "run_id",
        "source_ref",
        "model_used",
        "variant_name",
        "narrative_excerpt",
        "score_readability",
        "score_understandability",
        "score_factual_credibility",
        "score_citation_quality",
        "judge_model",
        "rubric_version",
        "scored_at_utc",
        "rationale_brief",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for row in rows_out:
            w.writerow(row)

    with OUT_JSONL.open("w", encoding="utf-8") as jf:
        for obj in jsonl_lines:
            jf.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Wrote {OUT_CSV} and {OUT_JSONL} using judge {judge.judge_model!r} (default {DEFAULT_EVALUATION_JUDGE_MODEL!r}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
