#!/usr/bin/env python3
"""
Legacy entry point: paper rows are defined in evaluation/paper_judge_cases.py.

Real rubric scores must come from the LLM judge. Run:

  python scripts/run_paper_judge_export.py

That writes evaluation_paper_export.csv and evaluation_paper_judge_raw.jsonl using
StandardQualityScorer (same code path as batch evaluation).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    print(
        "Paper CSV with real judge scores: run\n"
        "  python scripts/run_paper_judge_export.py\n"
        "from the repository root (requires .env with AI_GATEWAY_KEY and full config).\n"
        "Case definitions: evaluation/paper_judge_cases.py",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
