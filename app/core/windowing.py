"""
Windowing and chunking for LLM context construction.

Breaks long case-note evidence into model-safe chunks with configurable
overlap. Adapted for Redcar's CaseNoteRow and PatientEvidence models.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

from app.core.models import CaseNoteRow, EvidenceItem, PatientEvidence
from app.utils.windowing_defaults import WindowingDefaultValues


@dataclass(frozen=True)
class WindowConfig:
    """
    Configuration for case-note and evidence windowing.

    Default numeric fields mirror ``WindowingDefaultValues`` (env-driven in production
    via ``get_settings`` / ``window_config_from_windowing_settings``).

    Attributes:
        max_chars: Maximum characters per chunk (~6k tokens at ~4 chars/token).
        overlap_chars: Overlap between consecutive chunks for context continuity.
        hard_max_event_chars: Safety truncation for a single huge event.
        max_chunks: Maximum number of chunks to emit (cap for LLM context).
        max_detail_chars_per_event: If set, truncate each row's ``casenote_details`` to
            this length before JSON serialization. If None, use full details (subject
            to ``hard_max_event_chars`` on the serialized line).
    """

    max_chars: int = WindowingDefaultValues.MAX_CHARS_PER_CHUNK
    overlap_chars: int = WindowingDefaultValues.OVERLAP_CHARS
    hard_max_event_chars: int = WindowingDefaultValues.HARD_MAX_EVENT_CHARS
    max_chunks: int = WindowingDefaultValues.MAX_LLM_CHUNKS
    max_detail_chars_per_event: Optional[int] = None


class EvidenceEventSerializer:
    """
    Serializes EvidenceItem to prompt-formatted lines for windowing.

    Uses the same format as RedcarPromptV1 evidence blocks.
    """

    @staticmethod
    def item_to_line(item: EvidenceItem) -> str:
        """Format a single EvidenceItem as a prompt line."""
        citation_str = ", ".join(f"r{c.row_id}" for c in item.citations)
        if item.dni_event_type:
            return f"- DNI Event: {item.dni_event_type} | Evidence: {item.text_snippet} [{citation_str}]\n"
        return f"- {item.category.value}: {item.text_snippet} [{citation_str}]\n"


class CaseNoteEventSerializer:
    """
    Serializes CaseNoteRow to a JSON-like event string for windowing.

    Each event includes row_id for citation backlinking in prompts.
    """

    @staticmethod
    def to_event(row: CaseNoteRow, *, max_detail_chars: Optional[int] = None) -> Dict:
        """Convert a CaseNoteRow to a serializable event dict (row_id preserved for [rN] cites)."""
        details = row.casenote_details or ""
        if max_detail_chars is not None:
            details = details[:max_detail_chars]
        return {
            "type": "case_note",
            "row_id": row.row_id,
            "las_id": row.las_id,
            "casenote_date": row.casenote_date.isoformat(),
            "casenote_type": row.casenote_type,
            "casenote_details": details,
            "deceased_flag": row.deceased_flag,
            "considered_disabled": row.considered_disabled,
            "lives_alone_flag": row.lives_alone_flag,
        }

    @staticmethod
    def to_text(event: Dict, hard_max: int) -> str:
        """Serialize event to a single line of text for chunking."""
        s = json.dumps(event, ensure_ascii=False, default=str)
        if len(s) > hard_max:
            s = s[: hard_max - 15] + "...(truncated)"
        return s + "\n"


class CaseNoteWindower:
    """
    Windows a sequence of CaseNoteRow into model-safe chunks.

    Uses overlap between chunks for context continuity. Produces at most
    max_chunks chunks.
    """

    def __init__(self, config: WindowConfig) -> None:
        self._config = config

    def window_rows(
        self,
        rows: List[CaseNoteRow],
    ) -> Iterator[Dict]:
        """
        Yield windowed chunks from case note rows.

        Yields:
            Dict with "chunk_index" and "text" keys.
        """
        cfg = self._config
        buf: List[str] = []
        buf_len = 0
        idx = 0

        for row in rows:
            event = CaseNoteEventSerializer.to_event(
                row,
                max_detail_chars=cfg.max_detail_chars_per_event,
            )
            line = CaseNoteEventSerializer.to_text(event, cfg.hard_max_event_chars)

            if len(line) >= cfg.max_chars:
                if buf:
                    yield {"chunk_index": idx, "text": "".join(buf)}
                    idx += 1
                    if idx >= cfg.max_chunks:
                        return
                    buf = []
                    buf_len = 0
                yield {"chunk_index": idx, "text": line[: cfg.max_chars]}
                idx += 1
                if idx >= cfg.max_chunks:
                    return
                continue

            if buf_len + len(line) > cfg.max_chars and buf:
                full = "".join(buf)
                yield {"chunk_index": idx, "text": full}
                idx += 1
                if idx >= cfg.max_chunks:
                    return

                overlap = full[-cfg.overlap_chars:] if cfg.overlap_chars > 0 else ""
                buf = [overlap] if overlap else []
                buf_len = len(overlap)

            buf.append(line)
            buf_len += len(line)

        if buf and idx < cfg.max_chunks:
            yield {"chunk_index": idx, "text": "".join(buf)}


def window_case_notes(
    rows: List[CaseNoteRow],
    config: Optional[WindowConfig] = None,
) -> List[str]:
    """
    Convenience: window rows and return list of chunk text strings.

    Args:
        rows: Sorted case note rows (by date).
        config: WindowConfig; uses defaults if None.

    Returns:
        List of chunk text strings, up to ``max_chunks`` from the forward pass, plus
        optionally one **tail** chunk when the latest row would otherwise be omitted
        (see ``windowing_tail.append_tail_chunk_if_latest_row_missing``).
    """
    cfg = config or WindowConfig()
    windower = CaseNoteWindower(cfg)
    chunks: List[str] = []
    for chunk in windower.window_rows(rows):
        chunks.append(chunk["text"])

    from app.core.windowing_tail import append_tail_chunk_if_latest_row_missing

    return append_tail_chunk_if_latest_row_missing(rows, chunks, cfg)


class EvidenceWindower:
    """
    Windows PatientEvidence into model-safe chunks.

    Serializes key_evidence and current_context to lines, then chunks
    with overlap. Used when evidence exceeds context limits.
    """

    def __init__(self, config: WindowConfig) -> None:
        self._config = config

    def _evidence_to_lines(self, evidence: PatientEvidence) -> List[str]:
        """Convert PatientEvidence to a list of formatted lines."""
        lines: List[str] = []
        lines.append("KEY EVIDENCE (DNI + safeguarding + major events):\n")
        for item in evidence.key_evidence:
            lines.append(EvidenceEventSerializer.item_to_line(item))
        lines.append("\nCURRENT CONTEXT EVIDENCE:\n")
        for item in evidence.current_context:
            lines.append(EvidenceEventSerializer.item_to_line(item))
        return lines

    def window_evidence(
        self,
        evidence: PatientEvidence,
    ) -> List[str]:
        """
        Window evidence into chunk strings.

        Returns:
            List of chunk text strings, up to max_chunks.
        """
        lines = self._evidence_to_lines(evidence)
        cfg = self._config
        chunks: List[str] = []
        buf: List[str] = []
        buf_len = 0
        idx = 0

        for line in lines:
            line_len = len(line)
            if line_len >= cfg.max_chars:
                if buf:
                    chunks.append("".join(buf))
                    idx += 1
                    if idx >= cfg.max_chunks:
                        return chunks
                    buf = []
                    buf_len = 0
                chunks.append(line[: cfg.max_chars])
                idx += 1
                if idx >= cfg.max_chunks:
                    return chunks
                continue

            if buf_len + line_len > cfg.max_chars and buf:
                full = "".join(buf)
                chunks.append(full)
                idx += 1
                if idx >= cfg.max_chunks:
                    return chunks
                overlap = full[-cfg.overlap_chars:] if cfg.overlap_chars > 0 else ""
                buf = [overlap] if overlap else []
                buf_len = len(overlap)

            buf.append(line)
            buf_len += line_len

        if buf and idx < cfg.max_chunks:
            chunks.append("".join(buf))

        return chunks


def window_patient_evidence(
    evidence: PatientEvidence,
    config: Optional[WindowConfig] = None,
) -> List[str]:
    """
    Convenience: window PatientEvidence and return list of chunk text strings.

    Args:
        evidence: PatientEvidence from EvidenceRetriever.
        config: WindowConfig; uses defaults if None.

    Returns:
        List of chunk text strings, up to max_chunks.
    """
    cfg = config or WindowConfig()
    windower = EvidenceWindower(cfg)
    return windower.window_evidence(evidence)
