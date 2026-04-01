"""
Prepare-phase signals for vectorless summarization: data volume, timeline span, gaps between notes.

Drives dynamic word-count targets and explicit instructions so the model acknowledges
limited data, sparse charts, and long silent periods — without inventing clinical facts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import List, Sequence, Tuple

from app.core.models import CaseNoteRow
from app.core.summary_profile_defaults import (
    DEFAULT_SUMMARY_PROFILE_THRESHOLDS,
    SummaryProfileThresholds,
)


class SummaryDataBand(str, Enum):
    """Coarse density of usable case-note material for one LAS."""

    sparse = "sparse"
    moderate = "moderate"
    rich = "rich"


@dataclass(frozen=True)
class SummaryDataProfile:
    """
    Computed from chronological case notes for prompt + length enforcement.

    Attributes:
        note_count: Number of case-note rows.
        first_note_date / last_note_date: Timeline bounds (None if no rows).
        span_days: Calendar days from first to last note (0 for single-day or one note).
        gap_pairs: (earlier_row_id, later_row_id, gap_days) for gaps >= 1 day, in order.
        longest_gap_days: Largest gap between consecutive notes (0 if <2 notes).
        long_gap_threshold_days: Threshold used to flag a "long" gap in prose.
        long_gaps_over_threshold: Subset of gap_pairs where gap_days >= threshold.
        band: sparse / moderate / rich → word targets.
        min_words / max_words: Inclusive narrative length target for this chart.
        prompt_paragraph: Short block inserted into the LLM prompt (coverage + gaps).
    """

    note_count: int
    first_note_date: datetime | None
    last_note_date: datetime | None
    span_days: int
    gap_pairs: Tuple[Tuple[int, int, int], ...]
    longest_gap_days: int
    long_gap_threshold_days: int
    long_gaps_over_threshold: Tuple[Tuple[int, int, int], ...]
    band: SummaryDataBand
    min_words: int
    max_words: int
    prompt_paragraph: str


def _sort_rows_chronological(rows: Sequence[CaseNoteRow]) -> List[CaseNoteRow]:
    return sorted(rows, key=lambda r: (r.casenote_date, r.row_id))


def _band_for_count(note_count: int, thresholds: SummaryProfileThresholds) -> SummaryDataBand:
    if note_count <= thresholds.sparse_max_notes:
        return SummaryDataBand.sparse
    if note_count <= thresholds.moderate_max_notes:
        return SummaryDataBand.moderate
    return SummaryDataBand.rich


def _word_targets(band: SummaryDataBand, thresholds: SummaryProfileThresholds) -> Tuple[int, int]:
    if band == SummaryDataBand.sparse:
        return thresholds.min_words_sparse, thresholds.max_words_sparse
    if band == SummaryDataBand.moderate:
        return thresholds.min_words_moderate, thresholds.max_words_moderate
    return thresholds.min_words_rich, thresholds.max_words_rich


def _build_prompt_paragraph(
    *,
    note_count: int,
    first_note_date: datetime | None,
    last_note_date: datetime | None,
    span_days: int,
    long_gaps: Sequence[Tuple[int, int, int]],
    threshold_days: int,
    band: SummaryDataBand,
    min_words: int,
    max_words: int,
) -> str:
    lines: List[str] = [
        "DATA COVERAGE (read carefully; do not invent facts beyond the notes):",
        f"- Case notes available for this summary: {note_count}.",
    ]
    if first_note_date and last_note_date:
        lines.append(
            f"- Timeline covered by these notes: {first_note_date.date().isoformat()} "
            f"to {last_note_date.date().isoformat()} (about {span_days} calendar days span)."
        )
    if note_count <= 1:
        lines.append(
            "- Chart is very limited: explicitly state that the summary is based on "
            "minimal case-note activity and that recent or ongoing needs may not be fully visible."
        )
    elif note_count <= 2:
        lines.append(
            "- Few notes are available: keep the narrative short and factual; avoid padding or "
            "speculation. Highlight that information may be incomplete."
        )

    if long_gaps:
        lines.append(
            f"- There was at least one long gap (≥{threshold_days} days) between consecutive "
            "dated notes. Briefly acknowledge that care activity or recording may have been "
            "intermittent across that period; do not invent events during the gap."
        )
        for earlier_id, later_id, gap_days in long_gaps[:3]:
            lines.append(
                f"  • ~{gap_days} days between note [r{earlier_id}] and [r{later_id}] "
                f"({gap_days // 30} months)."
            )
        if len(long_gaps) > 3:
            lines.append(f"  • ({len(long_gaps) - 3} additional long gap(s) not listed.)")

    lines.append(
        f"- Target length for this chart ({band.value}): about {min_words}–{max_words} words. "
        "If evidence is thin, stay at the lower end and say so."
    )
    return "\n".join(lines)


def build_summary_data_profile(
    rows: Sequence[CaseNoteRow],
    *,
    thresholds: SummaryProfileThresholds | None = None,
) -> SummaryDataProfile:
    """
    Derive density band, word targets, and a prompt paragraph from case-note rows.

    Args:
        rows: All case notes for one LAS (any order; sorted internally).
        thresholds: Optional overrides (defaults to ``DEFAULT_SUMMARY_PROFILE_THRESHOLDS``).

    Returns:
        ``SummaryDataProfile`` for injection into ``RedcarPromptV1``.

    Raises:
        ValueError: If ``rows`` is empty (callers should return 404 before this).
    """
    if not rows:
        raise ValueError("rows must be non-empty to build SummaryDataProfile.")
    th = thresholds or DEFAULT_SUMMARY_PROFILE_THRESHOLDS
    ordered = _sort_rows_chronological(rows)
    note_count = len(ordered)
    first = ordered[0].casenote_date
    last = ordered[-1].casenote_date
    span_days = max(0, (last.date() - first.date()).days)

    gap_pairs: List[Tuple[int, int, int]] = []
    longest = 0
    for prev, curr in zip(ordered, ordered[1:]):
        gap = max(0, (curr.casenote_date.date() - prev.casenote_date.date()).days)
        if gap >= 1:
            gap_pairs.append((prev.row_id, curr.row_id, gap))
        if gap > longest:
            longest = gap

    long_gaps = tuple(g for g in gap_pairs if g[2] >= th.long_gap_days)

    band = _band_for_count(note_count, th)
    min_w, max_w = _word_targets(band, th)
    paragraph = _build_prompt_paragraph(
        note_count=note_count,
        first_note_date=first,
        last_note_date=last,
        span_days=span_days,
        long_gaps=long_gaps,
        threshold_days=th.long_gap_days,
        band=band,
        min_words=min_w,
        max_words=max_w,
    )

    return SummaryDataProfile(
        note_count=note_count,
        first_note_date=first,
        last_note_date=last,
        span_days=span_days,
        gap_pairs=tuple(gap_pairs),
        longest_gap_days=longest,
        long_gap_threshold_days=th.long_gap_days,
        long_gaps_over_threshold=long_gaps,
        band=band,
        min_words=min_w,
        max_words=max_w,
        prompt_paragraph=paragraph,
    )
