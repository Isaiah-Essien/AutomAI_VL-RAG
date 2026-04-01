"""Tests for application config defaults (requires isolated env)."""
from __future__ import annotations

import pytest

from app.utils.config import get_settings


@pytest.fixture
def required_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minimal env so get_settings() can load."""
    monkeypatch.setenv("REDCAR_XLSX_PASSWORD", "pw")
    monkeypatch.setenv("AI_GATEWAY_KEY", "k")
    monkeypatch.setenv("DNI_CSV_PATH", "./data/dni.csv")
    monkeypatch.setenv("ADMIN_API_KEY", "admin")
    monkeypatch.setenv("LLM_PRIMARY_MODEL", "m1")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "m2")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "350")
    monkeypatch.setenv("LLM_PRIMARY_TIMEOUT_SECONDS", "50")
    monkeypatch.setenv("LLM_FALLBACK_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("RETRIEVER_MAX_ROWS_PER_DNI_EVENT", "2")
    monkeypatch.setenv("RETRIEVER_SNIPPET_CHAR_LIMIT", "280")
    monkeypatch.setenv("RETRIEVER_RECENT_CONTEXT_ROWS", "5")
    monkeypatch.setenv("TURSO_DATABASE_URL", "libsql://example.turso.io")
    monkeypatch.setenv("TURSO_AUTH_TOKEN", "tok")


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
