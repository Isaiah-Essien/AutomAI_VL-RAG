"""Unit tests for Langfuse prompt path parsing (folder vs prompt title)."""

from __future__ import annotations

from app.integrations.langfuse_integration import parse_langfuse_prompt_identifier


def test_parse_splits_folder_and_title_at_first_slash() -> None:
    folder, title = parse_langfuse_prompt_identifier("redcar_dev_prompts/redcar-longterm-summary-v1")
    assert folder == "redcar_dev_prompts"
    assert title == "redcar-longterm-summary-v1"


def test_parse_no_slash_entire_string_is_title() -> None:
    folder, title = parse_langfuse_prompt_identifier("single-segment-name")
    assert folder == ""
    assert title == "single-segment-name"


def test_parse_multiple_slashes_remainder_is_title() -> None:
    folder, title = parse_langfuse_prompt_identifier("a/b/c")
    assert folder == "a"
    assert title == "b/c"


def test_parse_empty_returns_empty_tuple() -> None:
    assert parse_langfuse_prompt_identifier("") == ("", "")
    assert parse_langfuse_prompt_identifier("   ") == ("", "")
