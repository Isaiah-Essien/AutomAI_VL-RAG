"""Tests for application config defaults (requires isolated env)."""
from __future__ import annotations

import pytest

from app.utils.config import get_settings


def test_windowing_enabled_by_default_when_unset(
    required_env: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WINDOWING_ENABLED", raising=False)
    settings = get_settings()
    assert settings.windowing.enabled is True


def test_windowing_stays_enabled_even_when_env_requests_disable(
    required_env: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WINDOWING_ENABLED", "false")
    settings = get_settings()
    assert settings.windowing.enabled is True
    assert settings.windowing.include_raw_case_notes is True


def test_summary_profile_long_gap_days_defaults_to_180(
    required_env: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SUMMARY_PROFILE_LONG_GAP_DAYS", raising=False)
    settings = get_settings()
    assert settings.summary_profile_long_gap_days == 180


def test_langfuse_summary_prompt_required_defaults_false(
    required_env: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGFUSE_SUMMARY_PROMPT_REQUIRED", raising=False)
    settings = get_settings()
    assert settings.langfuse_summary_prompt_required is False
