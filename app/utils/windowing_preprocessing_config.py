"""
Non-embedded RAG preprocessing: ``WindowConfig`` construction from loaded settings.

Env keys and numeric defaults live in ``windowing_defaults`` (single source of truth).
``get_settings`` reads those keys; ``window_config_from_windowing_settings`` maps
``WindowingSettings`` → ``WindowConfig`` so overlap, chunk size, and caps are not
reconstructed in multiple places.
"""
from __future__ import annotations

from typing import Optional, Protocol

from app.utils.windowing_defaults import WindowingDefaultValues


class _WindowingSettingsView(Protocol):
    """Duck-typed view of ``WindowingSettings`` for factory (avoids import cycles)."""

    max_chars_per_chunk: int
    overlap_chars: int
    max_llm_chunks: int
    hard_max_event_chars: int
    max_detail_chars_per_event: Optional[int]


def window_config_from_windowing_settings(ws: _WindowingSettingsView):
    """
    Build a ``WindowConfig`` from loaded windowing settings (single construction path).

    Uses the same chunk size, overlap, caps, and optional per-row detail truncation
    for raw case-note lines and structured evidence winders.
    """
    from app.core.windowing import WindowConfig

    return WindowConfig(
        max_chars=ws.max_chars_per_chunk,
        overlap_chars=ws.overlap_chars,
        hard_max_event_chars=ws.hard_max_event_chars,
        max_chunks=ws.max_llm_chunks,
        max_detail_chars_per_event=ws.max_detail_chars_per_event,
    )


def default_windowing_settings(**overrides: object):
    """
    Build ``WindowingSettings`` from defaults with optional field overrides.

    Used by tests and tooling to avoid duplicating constructor kwargs. Loads
    ``WindowingSettings`` lazily to avoid import cycles with ``config`` at module init.
    """
    from app.utils.config import WindowingSettings

    fields: dict[str, object] = {
        "enabled": WindowingDefaultValues.ENABLED,
        "max_chars_per_chunk": WindowingDefaultValues.MAX_CHARS_PER_CHUNK,
        "overlap_chars": WindowingDefaultValues.OVERLAP_CHARS,
        "max_llm_chunks": WindowingDefaultValues.MAX_LLM_CHUNKS,
        "include_raw_case_notes": WindowingDefaultValues.INCLUDE_RAW_CASE_NOTES,
        "hard_max_event_chars": WindowingDefaultValues.HARD_MAX_EVENT_CHARS,
        "max_detail_chars_per_event": None,
    }
    for k, v in overrides.items():
        fields[str(k)] = v
    return WindowingSettings(**fields)
