"""Unit tests for windowing env defaults and ``WindowConfig`` factory."""
from __future__ import annotations

from app.core.windowing import WindowConfig
from app.utils.windowing_defaults import WindowingDefaultValues as WD
from app.utils.windowing_preprocessing_config import window_config_from_windowing_settings


class _FakeWs:
    """Minimal stand-in for ``WindowingSettings``."""

    def __init__(self) -> None:
        self.max_chars_per_chunk = 12_000
        self.overlap_chars = 1_500
        self.max_llm_chunks = 4
        self.hard_max_event_chars = 90_000
        self.max_detail_chars_per_event = None


def test_factory_matches_settings_overlap_and_caps() -> None:
    """Factory copies overlap and limits from settings (no duplicate literals)."""
    ws = _FakeWs()
    cfg = window_config_from_windowing_settings(ws)
    assert cfg.max_chars == 12_000
    assert cfg.overlap_chars == 1_500
    assert cfg.max_chunks == 4
    assert cfg.hard_max_event_chars == 90_000
    assert cfg.max_detail_chars_per_event is None


def test_window_config_defaults_align_with_windowing_defaults() -> None:
    """``WindowConfig()`` defaults stay aligned with ``WindowingDefaultValues``."""
    cfg = WindowConfig()
    assert cfg.max_chars == WD.MAX_CHARS_PER_CHUNK
    assert cfg.overlap_chars == WD.OVERLAP_CHARS
    assert cfg.max_chunks == WD.MAX_LLM_CHUNKS
    assert cfg.hard_max_event_chars == WD.HARD_MAX_EVENT_CHARS
