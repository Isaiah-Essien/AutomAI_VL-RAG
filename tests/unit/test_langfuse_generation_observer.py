"""Unit tests for Langfuse generation recording (SDK v3 API + prompt linkage)."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.integrations.langfuse_integration import LangfuseGenerationObserver
from app.utils.config import LangfuseSettings


def test_record_completion_uses_start_observation_with_prompt() -> None:
    """Generations must use start_observation (not removed trace API) and pass prompt for analytics."""
    mock_client = MagicMock()
    mock_gen = MagicMock()
    mock_client.start_observation.return_value = mock_gen

    obs = object.__new__(LangfuseGenerationObserver)
    obs._client = mock_client

    fake_prompt = MagicMock(name="TextPromptClient")
    LangfuseGenerationObserver.record_completion(
        obs,
        trace_name="redcar_long_term_summary",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        output_text="out",
        usage_prompt_tokens=10,
        usage_completion_tokens=5,
        metadata={"las_id": 1},
        model_parameters={"temperature": 0.2},
        langfuse_managed_prompt=fake_prompt,
    )

    mock_client.start_observation.assert_called_once()
    call_kw = mock_client.start_observation.call_args.kwargs
    assert call_kw["name"] == "redcar_long_term_summary"
    assert call_kw["as_type"] == "generation"
    assert call_kw["prompt"] is fake_prompt
    assert call_kw["usage_details"] == {"prompt_tokens": 10, "completion_tokens": 5}
    mock_gen.end.assert_called_once()
    mock_client.flush.assert_called_once()


def test_build_observer_accepts_settings() -> None:
    s = LangfuseSettings(
        secret_key="sk",
        public_key="pk",
        host="https://cloud.langfuse.com",
        summary_prompt_name="f/p",
        summary_prompt_label="production",
    )
    o = LangfuseGenerationObserver(s)
    assert o._client is not None
