"""Tests for comma-safe sentence segmentation for citation snippets."""

from __future__ import annotations

from app.core.narrative_snippet_segmentation import segment_sentence_to_word_lists


def test_splits_on_commas_into_word_lists() -> None:
    text = "First clause here, second clause here."
    segs = segment_sentence_to_word_lists(text)
    assert len(segs) == 2
    assert segs[0] == ["First", "clause", "here"]
    assert segs[1] == ["second", "clause", "here"]


def test_single_segment_when_no_comma() -> None:
    assert segment_sentence_to_word_lists("One two three.") == [["One", "two", "three"]]
