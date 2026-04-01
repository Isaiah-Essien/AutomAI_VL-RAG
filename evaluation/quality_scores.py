"""
Structured scores from the standard quality rubric.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StandardQualityScores(BaseModel):
    """
    Four 1–10 scores plus optional judge rationale.

    Used for all workflow evaluations (deterministic, windowed, RAG, etc.).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rubric_version: str = Field(..., min_length=1)
    readability: int = Field(..., ge=1, le=10)
    understandability: int = Field(..., ge=1, le=10)
    factual_credibility: int = Field(..., ge=1, le=10)
    citation_quality: int = Field(..., ge=1, le=10)
    rationale_brief: str = Field(
        default="",
        description="One short paragraph explaining the scores (no patient identifiers).",
    )
