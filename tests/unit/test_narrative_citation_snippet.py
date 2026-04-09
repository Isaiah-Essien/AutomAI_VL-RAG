"""Tests for ``NarrativeCitationSnippetDeriver`` (short citation-aligned excerpts)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi import HTTPException

from app.core.models import CaseNoteRow
from app.core.narrative_citation_snippet import NarrativeCitationSnippetDeriver
from app.core.narrative_evidence import build_grouped_narrative_evidence, strip_inline_citations
from app.core.narrative_snippet_validators import token_is_orphan_possessive


def test_strip_inline_citations_normalizes_punctuation_spacing() -> None:
    assert strip_inline_citations("Text here [r1].") == "Text here."


def test_deriver_prefers_short_meaningful_ngram_not_full_sentence() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=500)
    text = "She has a learning disability and physical disabilities."
    out = deriver.derive(sentence_text=text, anchors=set())
    assert out != text
    assert len(out.split()) <= 6
    assert "disabilit" in out.lower()


def test_token_is_orphan_possessive_detects_bare_apostrophe_s() -> None:
    assert token_is_orphan_possessive("'s")
    assert token_is_orphan_possessive("\u2019s")
    assert not token_is_orphan_possessive("John's")
    assert not token_is_orphan_possessive("capacity")


def test_deriver_skips_orphan_possessive_opening() -> None:
    """Bare ``'s`` as its own token must not lead the snippet (LLM/segmentation artefact)."""
    deriver = NarrativeCitationSnippetDeriver(max_chars=120)
    text = "'s capacity to make decisions about his care was assessed."
    out = deriver.derive(sentence_text=text, anchors={"capacity", "decisions", "care"})
    assert not out.lower().startswith("'s")
    assert "capacity" in out.lower() or "decisions" in out.lower() or "care" in out.lower()


def test_deriver_prefers_anchor_aligned_span() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=120)
    text = (
        "Her mother has been experiencing health issues, "
        "including back pain and arthritis, which have impacted her ability to care."
    )
    out = deriver.derive(sentence_text=text, anchors={"arthritis", "pain", "back"})
    assert "back" in out.lower()
    assert "arthritis" in out.lower()
    assert not out.lower().startswith("her ")


def test_deriver_avoids_pronoun_led_lift_fragment() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=80)
    text = "Her through floor lift is overdue for service."
    out = deriver.derive(sentence_text=text, anchors={"lift", "floor", "through"})
    assert "lift" in out.lower()
    assert not out.lower().startswith("her ")


def test_deriver_does_not_cross_comma_into_next_clause() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=120)
    text = (
        "Following a series of falls resulting in multiple fractures, "
        "Ken received support from Hospital at Home."
    )
    out = deriver.derive(sentence_text=text, anchors={"falls", "fractures", "hospital"})
    assert "Ken" not in out
    assert "fractures" in out.lower()


def test_deriver_avoids_including_a_history_fragment() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=120)
    text = (
        "His journey includes managing multiple health conditions, "
        "including a history of TIA, osteoarthritis, and hypertension."
    )
    out = deriver.derive(sentence_text=text, anchors={"tia", "hypertension", "conditions"})
    assert "including a" not in out.lower()


def test_deriver_rejects_of_led_and_which_left_fragments() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=120)
    text = "There has been a series of falls one of which left her in hospital."
    out = deriver.derive(sentence_text=text, anchors={"falls", "hospital", "series"})
    assert not out.lower().startswith("of ")
    assert not out.endswith("left")
    assert "of which" not in out.lower()


def test_deriver_does_not_end_on_which_or_of() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=120)
    text = "There has been a series of falls one of which required hospital review."
    out = deriver.derive(sentence_text=text, anchors={"falls", "hospital", "review"})
    last = out.split()[-1].lower().rstrip(".,;:")
    assert last not in ("which", "of", "that", "who", "whom", "when", "where", "why", "how")


def test_deriver_extends_physical_disabilities() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=120)
    text = "Assessment noted learning disability and physical disabilities."
    out = deriver.derive(sentence_text=text, anchors=set())
    assert "physical disabilities" in out.lower()


def test_deriver_respects_char_cap_on_long_ngram() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=28)
    text = "Alpha bravo charlie delta echo foxtrot golf hotel india."
    out = deriver.derive(sentence_text=text, anchors=set())
    assert len(out) <= 29
    assert len(out.split()) <= 6


def test_deriver_tie_prefers_earlier_ngram() -> None:
    deriver = NarrativeCitationSnippetDeriver(max_chars=80)
    text = "First clause here, second clause here."
    out = deriver.derive(sentence_text=text, anchors=set())
    assert out.startswith("First")


def _case_row(rid: int, details: str) -> CaseNoteRow:
    return CaseNoteRow(
        row_id=rid,
        las_id=1,
        casenote_date=datetime(2021, 6, 1, 12, 0, tzinfo=timezone.utc),
        casenote_type="Home Visit",
        casenote_details=details,
    )


def test_build_grouped_evidence_snippet_avoids_orphan_possessive() -> None:
    narrative = (
        "'s capacity to make decisions about finances was discussed [r825][r803]."
    )
    row_index = {
        825: _case_row(825, "MCA assessment."),
        803: _case_row(803, "Police contact noted."),
    }
    groups = build_grouped_narrative_evidence(
        narrative_with_citations=narrative,
        row_index=row_index,
        dni_row_map={},
        snippet_max_chars=280,
    )
    assert len(groups) == 1
    assert not groups[0].snippet.lower().startswith("'s")


def test_build_grouped_evidence_snippet_is_short_phrase() -> None:
    narrative = "She has osteoporosis and uses a walking frame [r10]."
    row_index = {10: _case_row(10, "Osteoporosis discussed; mobility aids reviewed.")}
    groups = build_grouped_narrative_evidence(
        narrative_with_citations=narrative,
        row_index=row_index,
        dni_row_map={},
        snippet_max_chars=280,
    )
    assert len(groups) == 1
    snip = groups[0].snippet.lower()
    assert "osteoporosis" in snip or "walking" in snip or "mobility" in snip
    assert len(groups[0].snippet.split()) <= 6


def test_build_grouped_evidence_rejects_missing_row() -> None:
    narrative = "Unknown cite [r999]."
    with pytest.raises(HTTPException) as exc:
        build_grouped_narrative_evidence(
            narrative_with_citations=narrative,
            row_index={},
            dni_row_map={},
            snippet_max_chars=280,
        )
    assert exc.value.status_code == 422
