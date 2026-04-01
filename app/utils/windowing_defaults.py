"""
Single source for windowing env var names and default values (non-embedded RAG preprocessing).

Used by ``get_settings``, ``WindowConfig`` fallbacks, evaluation variants, and tests.
Tune behavior via the corresponding environment variables in ``.env``.
"""


class WindowingEnvKeys:
    """Environment variable names for windowing / chunk preprocessing."""

    ENABLED = "WINDOWING_ENABLED"
    MAX_CHARS_PER_CHUNK = "MAX_CHARS_PER_CHUNK"
    OVERLAP_CHARS = "OVERLAP_CHARS"
    MAX_LLM_CHUNKS = "MAX_LLM_CHUNKS"
    INCLUDE_RAW_CASE_NOTES = "WINDOWING_INCLUDE_RAW_CASE_NOTES"
    HARD_MAX_EVENT_CHARS = "WINDOWING_HARD_MAX_EVENT_CHARS"
    MAX_DETAIL_CHARS_PER_EVENT = "WINDOWING_MAX_DETAIL_CHARS_PER_EVENT"


class WindowingDefaultValues:
    """Default numeric and boolean values when env vars are unset."""

    ENABLED = True
    MAX_CHARS_PER_CHUNK = 24_000
    OVERLAP_CHARS = 2_000
    MAX_LLM_CHUNKS = 16
    INCLUDE_RAW_CASE_NOTES = True
    HARD_MAX_EVENT_CHARS = 80_000
