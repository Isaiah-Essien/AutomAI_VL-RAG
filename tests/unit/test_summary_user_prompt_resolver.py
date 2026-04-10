"""Tests for Langfuse-first summary user prompt resolution."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.services.summary_user_prompt_resolver import SummaryUserPromptResolver
from app.utils.config import get_settings


def test_required_without_langfuse_client_returns_503(
    required_env: object,
    monkeypatch: pytest.MonkeyPatch,
    sample_patient_evidence: object,
) -> None:
    """
    When LANGFUSE_SUMMARY_PROMPT_REQUIRED is true and Langfuse is not configured,
    resolve must not fall back to in-repo prompts.
    """
    for key in ("LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LANGFUSE_SUMMARY_PROMPT_REQUIRED", "true")
    settings = get_settings()
    assert settings.langfuse is None
    assert settings.langfuse_summary_prompt_required is True

    resolver = SummaryUserPromptResolver(settings, None)
    with pytest.raises(HTTPException) as exc_info:
        resolver.resolve(
            patient_evidence=sample_patient_evidence,
            chunk_texts=None,
            raw_case_note_chunk_texts=None,
            data_profile=None,
        )
    assert exc_info.value.status_code == 503
