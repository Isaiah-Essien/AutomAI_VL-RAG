"""
Paper evaluation rows: narratives and evidence for StandardQualityScorer.

Narratives are verbatim from automai_best_response.json and unit tests (source_ref).
Evidence JSON for the AutomAI exemplar matches the repository export; other rows use
empty evidence lists because paired snippets are not stored in-repo.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTOMAI_JSON = ROOT / "automai_best_response.json"

MODELS = [
    "meta/llama-4-maverick",
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "meta/llama-4-maverick",
]
VARIANTS = [
    "windowing_24k_2k_6",
    "baseline_no_windowing",
    "windowing_12k_1k_8",
]


@dataclass(frozen=True)
class PaperJudgeCase:
    run_id: str
    source_ref: str
    model_used: str
    variant_name: str
    narrative_excerpt: str
    narrative_for_judge: str
    evidence_json: str
    las_id: int


def _load_automai() -> tuple[dict, str, str]:
    data = json.loads(AUTOMAI_JSON.read_text(encoding="utf-8"))
    narrative = str(data["summary"]["narrative"]).strip()
    evidence = json.dumps(data.get("evidence", []), ensure_ascii=False)
    return data, narrative, evidence


def iter_paper_judge_cases() -> list[PaperJudgeCase]:
    data, auto_narr, auto_evidence = _load_automai()
    las_automai = int(data["demographics"]["las_id"])
    excerpt_520 = auto_narr[:520] + ("..." if len(auto_narr) > 520 else "")
    fixtures: list[tuple[str, str]] = [
        ("automai_best_response.json:summary.narrative", excerpt_520),
        ("tests/unit/test_narrative_citation_snippet.py", "She has osteoporosis and uses a walking frame [r10]."),
        (
            "tests/unit/test_narrative_citation_snippet.py",
            "'s capacity to make decisions about finances was discussed [r825][r803].",
        ),
        ("tests/unit/test_research_plot_frames.py", "Patient shows stable condition."),
        ("tests/unit/test_research_plot_frames.py", "First sentence here."),
        ("tests/unit/test_research_plot_frames.py", "Second sentence there."),
        ("tests/unit/test_run_record_builder.py", "Summary text for evaluation."),
        ("tests/unit/test_result_store.py", "Narrative one."),
        ("tests/integration/test_evaluation_plots.py", "Short text."),
        ("tests/unit/test_quality_scorer.py (prompt)", "Hello world."),
    ]
    out: list[PaperJudgeCase] = []
    for i, ((src, excerpt)) in enumerate(fixtures, start=1):
        excerpt_clean = excerpt.replace("\n", " ").replace("\r", " ")
        if i == 1:
            narrative_for_judge = auto_narr
            evidence = auto_evidence
            las = las_automai
        else:
            narrative_for_judge = excerpt_clean
            evidence = "[]"
            las = 1000 + i
        out.append(
            PaperJudgeCase(
                run_id=f"paper_row_{i:02d}",
                source_ref=src,
                model_used=MODELS[(i - 1) % len(MODELS)],
                variant_name=VARIANTS[(i - 1) % len(VARIANTS)],
                narrative_excerpt=excerpt_clean,
                narrative_for_judge=narrative_for_judge,
                evidence_json=evidence,
                las_id=las,
            )
        )
    return out
