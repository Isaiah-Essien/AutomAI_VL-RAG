"""
LLM-based judge for standard quality scores (1–10 per dimension).

Reusable across summary workflows; configure judge model via environment.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from app.utils.config import Settings
from evaluation.judge_config import DEFAULT_EVALUATION_JUDGE_MODEL
from evaluation.quality_scores import StandardQualityScores
from evaluation.standard_quality_rubric import RUBRIC_DIMENSIONS, STANDARD_QUALITY_RUBRIC_VERSION

logger = logging.getLogger(__name__)


def _parse_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from model output (raw or fenced)."""
    s = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if fence:
        s = fence.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            s = s[start : end + 1]
    return json.loads(s)


def build_judge_user_prompt(
    *,
    narrative: str,
    evidence_json: str,
    las_id: int,
) -> str:
    """Build the user message for the quality judge."""
    dims = "\n".join(f"- {name}: {desc}" for name, desc in RUBRIC_DIMENSIONS)
    return f"""
You are an expert evaluator of social care case-note summaries for African contexts.

Rubric version: {STANDARD_QUALITY_RUBRIC_VERSION}

Score each dimension from 1 (poor) to 10 (excellent):

{dims}

Patient LAS ID (for context only; do not repeat in rationale): {las_id}

--- SUMMARY TO EVALUATE ---
{narrative}

--- STRUCTURED EVIDENCE (snippets and cited rows; for grounding checks) ---
{evidence_json}

Respond with ONLY a JSON object (no markdown) with exactly these keys:
"readability" (integer 1-10),
"understandability" (integer 1-10),
"factual_credibility" (integer 1-10),
"citation_quality" (integer 1-10),
"rationale_brief" (string, one short paragraph, no patient names or identifiers).
""".strip()


@dataclass(frozen=True)
class JudgeScoringResult:
    """
    One judge call: validated scores plus the raw model text for CSV auditing.

    Attributes:
        scores: Parsed and validated rubric scores.
        raw_model_text: Exact assistant message (typically JSON) returned by the judge.
    """

    scores: StandardQualityScores
    raw_model_text: str


class StandardQualityScorer:
    """
    Calls a judge LLM to produce StandardQualityScores.

    Environment:
        EVALUATION_JUDGE_MODEL: gateway model id (e.g. ``openai/gpt-5.4``). If unset, uses
            :data:`DEFAULT_EVALUATION_JUDGE_MODEL`, then ``LLM_FALLBACK_MODEL``.
        EVALUATION_JUDGE_TIMEOUT_SECONDS: float (default 90).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        timeout = float(os.getenv("EVALUATION_JUDGE_TIMEOUT_SECONDS") or "90")
        self._client = OpenAI(
            api_key=settings.ai_gateway_key,
            base_url=settings.ai_gateway_base_url,
            timeout=timeout,
        )
        env_model = (os.getenv("EVALUATION_JUDGE_MODEL") or "").strip()
        self._model = env_model or DEFAULT_EVALUATION_JUDGE_MODEL or settings.llm.fallback_model

    @property
    def judge_model(self) -> str:
        """Model id used for scoring."""
        return self._model

    def score(
        self,
        *,
        narrative: str,
        evidence_json: str,
        las_id: int,
    ) -> JudgeScoringResult:
        """
        Produce rubric scores for one summary and return the raw judge text for logging.

        Raises:
            ValueError: If the judge response cannot be parsed or validated.
        """
        user_prompt = build_judge_user_prompt(
            narrative=narrative,
            evidence_json=evidence_json,
            las_id=las_id,
        )
        system = (
            "You output only valid JSON. All scores are integers from 1 to 10. "
            "Be consistent and conservative: reserve 9–10 for exceptional outputs."
        )
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=600,
        )
        raw = self._extract_text(resp)
        if not raw:
            raise ValueError("Judge model returned empty content.")
        data = _parse_json_object(raw)
        scores = StandardQualityScores(
            rubric_version=STANDARD_QUALITY_RUBRIC_VERSION,
            readability=int(data["readability"]),
            understandability=int(data["understandability"]),
            factual_credibility=int(data["factual_credibility"]),
            citation_quality=int(data["citation_quality"]),
            rationale_brief=str(data.get("rationale_brief", "")).strip(),
        )
        return JudgeScoringResult(scores=scores, raw_model_text=raw)

    @staticmethod
    def _extract_text(response: Any) -> str:
        try:
            choices = getattr(response, "choices", None)
            if not choices:
                return ""
            msg = getattr(choices[0], "message", None)
            if not msg:
                return ""
            return (getattr(msg, "content", "") or "").strip()
        except Exception:
            return ""
