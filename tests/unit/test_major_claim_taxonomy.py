"""Unit tests for major claim taxonomy and prompt guidance block."""

from __future__ import annotations

from app.core.major_claim_taxonomy import MajorClaimCategory, MajorClaimsCitationGuidance


def test_major_claim_category_count_matches_prompt_rows() -> None:
    """Each enum member used in guidance must appear exactly once in ordered rows."""
    ordered = MajorClaimsCitationGuidance.ordered_categories()
    assert MajorClaimsCitationGuidance.category_count() == len(ordered)
    assert len(set(ordered)) == len(ordered)
    assert set(ordered) == set(MajorClaimCategory)


def test_prompt_section_contains_stable_headers_and_numbered_rows() -> None:
    """Guidance block is non-empty and uses the expected structure for the LLM."""
    text = MajorClaimsCitationGuidance.prompt_section()
    assert "MAJOR CLAIMS AND CITATIONS" in text
    assert "Spread citations across several sentences" in text
    assert "1. **Placement & living situation**" in text
    assert "9. **Current plan & outlook**" in text
    assert len(text) > 400
