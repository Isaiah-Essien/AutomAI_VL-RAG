"""
Standard quality rubric for Redcar summary evaluation.

Use this rubric for all workflows (windowing, future vector RAG, etc.) so
scores are comparable across experiments.
"""
from __future__ import annotations

# Bump when rubric text or scale meaning changes (stored in CSV/manifest).
STANDARD_QUALITY_RUBRIC_VERSION = "standard_quality_v1"

# Each dimension is scored 1 (poor) through 10 (excellent).
RUBRIC_DIMENSIONS = (
    (
        "readability",
        "How clear, fluent, and easy to read is the prose? "
        "Consider sentence structure, jargon, and flow for readers in African social care contexts.",
    ),
    (
        "understandability",
        "How easy is it to grasp the client's situation, needs, and trajectory? "
        "Consider coherence, structure, and absence of confusion.",
    ),
    (
        "factual_credibility",
        "How well-grounded does the summary appear in the supplied evidence? "
        "Penalise invented facts, contradictions, or claims not supported by context.",
    ),
    (
        "citation_quality",
        "How appropriate and consistent is use of row citations (e.g. [r12])? "
        "Consider presence where needed, alignment with claims, and absence of spurious citations.",
    ),
)
