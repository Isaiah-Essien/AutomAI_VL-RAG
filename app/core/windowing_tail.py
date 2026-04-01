"""
Append a tail chunk when chronological windowing stops before the latest case-note rows.

Long histories hit ``max_chunks`` before the timeline end; late events (e.g. deaths) may only
appear in the final rows. A dedicated tail chunk preserves recent continuity without
replacing the forward windowing pass.
"""
from __future__ import annotations

import re
from typing import List, Optional

from app.core.models import CaseNoteRow
from app.core.windowing import CaseNoteEventSerializer, WindowConfig


def _row_ids_in_serialized_text(text: str) -> set[int]:
    """Extract JSON ``row_id`` integers from chunked case-note text."""
    return {int(m.group(1)) for m in re.finditer(r'"row_id"\s*:\s*(\d+)', text)}


def _build_tail_chunk_from_recent_rows(rows_sorted: List[CaseNoteRow], cfg: WindowConfig) -> Optional[str]:
    """
    Pack the most recent rows (from the end) into one chunk up to ``max_chars``.

    Rows are emitted in chronological order within the tail chunk.
    """
    if not rows_sorted:
        return None
    lines: List[str] = []
    buf_len = 0
    for row in reversed(rows_sorted):
        event = CaseNoteEventSerializer.to_event(
            row,
            max_detail_chars=cfg.max_detail_chars_per_event,
        )
        line = CaseNoteEventSerializer.to_text(event, cfg.hard_max_event_chars)
        if buf_len + len(line) > cfg.max_chars and lines:
            break
        lines.insert(0, line)
        buf_len += len(line)
    if not lines:
        return None
    return (
        "RECENT CASE NOTES (tail continuity; may overlap earlier chunks; cite [rN] consistently):\n"
        + "".join(lines)
    )


def append_tail_chunk_if_latest_row_missing(
    rows_sorted: List[CaseNoteRow],
    chunks: List[str],
    cfg: WindowConfig,
) -> List[str]:
    """
    If the last chronological row is not present in any chunk, append a tail chunk.

    Args:
        rows_sorted: All case notes for the patient (sorted by date / row order).
        chunks: Chunk strings from ``CaseNoteWindower``.
        cfg: Same window config used for the primary pass.

    Returns:
        Possibly extended chunk list (never mutates the input list in place).
    """
    if not rows_sorted or not chunks:
        return list(chunks)
    last_id = rows_sorted[-1].row_id
    combined = "".join(chunks)
    if last_id in _row_ids_in_serialized_text(combined):
        return list(chunks)
    tail = _build_tail_chunk_from_recent_rows(rows_sorted, cfg)
    if not tail:
        return list(chunks)
    out = list(chunks)
    out.append(tail)
    return out
