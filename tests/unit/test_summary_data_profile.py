"""Unit tests for prepare-phase summary data profiling (density, gaps, word bands)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core.models import CaseNoteRow
from app.core.summary_data_profile import (
    SummaryDataBand,
    build_summary_data_profile,
)
from app.core.summary_profile_defaults import SummaryProfileThresholds


def _dt(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, 0, tzinfo=timezone.utc)


def _row(rid: int, when: datetime, text: str = "Note body.") -> CaseNoteRow:
    return CaseNoteRow(
        row_id=rid,
        las_id=1,
        casenote_date=when,
        casenote_type="Visit",
        casenote_details=text,
    )


class TestBuildSummaryDataProfile:
    """Tests for ``build_summary_data_profile``."""

    def test_empty_rows_raises(self) -> None:
        """Profile requires at least one case note."""
        with pytest.raises(ValueError, match="non-empty"):
            build_summary_data_profile([])

    def test_single_note_is_sparse_with_limited_language(self) -> None:
        """One note → sparse band and explicit minimal-data wording."""
        rows = [_row(0, _dt(2024, 5, 1))]
        p = build_summary_data_profile(rows)
        assert p.band == SummaryDataBand.sparse
        assert p.min_words == 40 and p.max_words == 80
        assert "minimal case-note activity" in p.prompt_paragraph.lower()
        assert p.longest_gap_days == 0
        assert p.long_gaps_over_threshold == ()

    def test_two_notes_sparse(self) -> None:
        """Two notes stay in sparse band."""
        rows = [_row(0, _dt(2024, 1, 1)), _row(1, _dt(2024, 1, 2))]
        p = build_summary_data_profile(rows)
        assert p.band == SummaryDataBand.sparse
        assert "few notes" in p.prompt_paragraph.lower()

    def test_three_notes_moderate(self) -> None:
        """Three notes → moderate by default thresholds."""
        rows = [
            _row(0, _dt(2024, 1, 1)),
            _row(1, _dt(2024, 2, 1)),
            _row(2, _dt(2024, 3, 1)),
        ]
        p = build_summary_data_profile(rows)
        assert p.band == SummaryDataBand.moderate
        assert p.min_words == 100 and p.max_words == 160

    def test_thirteen_notes_rich(self) -> None:
        """More than moderate_max_notes (12) → rich band."""
        rows = [_row(i, _dt(2024, 1, i + 1)) for i in range(13)]
        p = build_summary_data_profile(rows)
        assert p.band == SummaryDataBand.rich
        assert p.min_words == 150 and p.max_words == 220

    def test_long_gap_between_notes_flagged(self) -> None:
        """Gap ≥ default threshold (180 days) appears in prompt and long_gaps tuple."""
        rows = [
            _row(0, _dt(2024, 1, 1)),
            _row(1, _dt(2024, 7, 10)),
        ]
        p = build_summary_data_profile(rows)
        assert p.longest_gap_days >= 180
        assert len(p.long_gaps_over_threshold) >= 1
        assert "long gap" in p.prompt_paragraph.lower()
        assert "intermittent" in p.prompt_paragraph.lower()

    def test_custom_threshold_flags_shorter_gap(self) -> None:
        """Lower long_gap_days surfaces smaller calendar gaps."""
        th = SummaryProfileThresholds(long_gap_days=30)
        rows = [
            _row(0, _dt(2024, 1, 1)),
            _row(1, _dt(2024, 3, 1)),
        ]
        p = build_summary_data_profile(rows, thresholds=th)
        assert len(p.long_gaps_over_threshold) >= 1

    def test_unsorted_input_sorted_by_date(self) -> None:
        """Rows are ordered chronologically for gaps."""
        rows = [
            _row(2, _dt(2024, 3, 1)),
            _row(0, _dt(2024, 1, 1)),
            _row(1, _dt(2024, 2, 1)),
        ]
        p = build_summary_data_profile(rows)
        assert p.first_note_date == _dt(2024, 1, 1)
        assert p.last_note_date == _dt(2024, 3, 1)
        assert p.gap_pairs[0][0] == 0 and p.gap_pairs[0][1] == 1
