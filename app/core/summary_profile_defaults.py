"""
Tunable thresholds for summary data-density profiling (no env reads; import and override in tests).

Used when classifying sparse vs moderate vs rich charts and flagging long gaps between notes.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SummaryProfileThresholds:
    """
    Heuristics for dynamic word targets and gap signalling.

    Attributes:
        long_gap_days: Gap between consecutive case-note dates at or above this is called out
            in the prompt (e.g. 180 ≈ six months).
        sparse_max_notes: At most this many notes → sparse band (unless overridden by span).
        moderate_max_notes: At most this many notes → moderate band; above → rich.
        min_words_sparse / max_words_sparse: Word-count band for sparse charts.
        min_words_moderate / max_words_moderate: Band for moderate.
        min_words_rich / max_words_rich: Band for rich.
    """

    long_gap_days: int = 180
    sparse_max_notes: int = 2
    moderate_max_notes: int = 12
    min_words_sparse: int = 40
    max_words_sparse: int = 80
    min_words_moderate: int = 100
    max_words_moderate: int = 160
    min_words_rich: int = 150
    max_words_rich: int = 220


DEFAULT_SUMMARY_PROFILE_THRESHOLDS = SummaryProfileThresholds()
