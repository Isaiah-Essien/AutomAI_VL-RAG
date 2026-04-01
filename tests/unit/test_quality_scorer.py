"""Unit tests for standard quality scoring."""
from __future__ import annotations

import pytest

from evaluation.quality_scores import StandardQualityScores
from evaluation.quality_scorer import _parse_json_object, build_judge_user_prompt


class TestParseJsonObject:
    """Tests for JSON extraction."""

    def test_raw_json(self) -> None:
        data = _parse_json_object('{"readability": 7, "x": 1}')
        assert data["readability"] == 7

    def test_fenced_json(self) -> None:
        text = 'Here:\n```json\n{"readability": 8}\n```'
        data = _parse_json_object(text)
        assert data["readability"] == 8


class TestBuildJudgeUserPrompt:
    """Tests for judge prompt builder."""

    def test_contains_dimensions(self) -> None:
        p = build_judge_user_prompt(narrative="Hello world.", evidence_json="[]", las_id=42)
        assert "readability" in p.lower()
        assert "Hello world." in p
        assert "42" in p


class TestStandardQualityScores:
    """Tests for StandardQualityScores model."""

    def test_valid_scores(self) -> None:
        s = StandardQualityScores(
            rubric_version="standard_quality_v1",
            readability=5,
            understandability=6,
            factual_credibility=7,
            citation_quality=8,
            rationale_brief="ok",
        )
        assert s.readability == 5

    def test_rejects_out_of_range(self) -> None:
        with pytest.raises(Exception):
            StandardQualityScores(
                rubric_version="v1",
                readability=11,
                understandability=1,
                factual_credibility=1,
                citation_quality=1,
            )
