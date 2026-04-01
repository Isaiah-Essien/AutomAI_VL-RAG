"""
Builds windowed raw case-note chunks and structured evidence chunks for summarization.

When windowing is enabled, both streams use the same ``WindowConfig`` (char limits,
overlap, max chunks) so DB-sourced notes and retriever output stay model-safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from app.core.models import CaseNoteRow, PatientEvidence
from app.core.windowing import EvidenceWindower, window_case_notes
from app.utils.config import WindowingSettings
from app.utils.windowing_preprocessing_config import window_config_from_windowing_settings


@dataclass(frozen=True)
class WindowedPromptChunks:
    """Chunk lists for ``RedcarPromptV1`` and a total chunk count for timings."""

    evidence_chunk_texts: Optional[List[str]]
    raw_case_note_chunk_texts: Optional[List[str]]
    chunks_used: int


class SummaryPromptWindowingBuilder:
    """
    Produces optional chunked text for raw DB case notes and for structured evidence.

    Raw chunks serialize each row (date, type, full ``casenote_details``) with row_id
    for citations; evidence chunks mirror ``EvidenceWindower`` output.
    """

    @staticmethod
    def build(
        *,
        patient_rows: List[CaseNoteRow],
        patient_evidence: PatientEvidence,
        windowing: WindowingSettings,
    ) -> WindowedPromptChunks:
        """
        Build chunk lists when windowing is enabled; otherwise return a single-chunk signal.

        Returns:
            WindowedPromptChunks: ``evidence_chunk_texts`` / ``raw_case_note_chunk_texts``
            are None when windowing is disabled. ``chunks_used`` is at least 1.
        """
        if not windowing.enabled:
            return WindowedPromptChunks(
                evidence_chunk_texts=None,
                raw_case_note_chunk_texts=None,
                chunks_used=1,
            )

        cfg = window_config_from_windowing_settings(windowing)
        rows_sorted = sorted(patient_rows, key=lambda r: (r.casenote_date, r.row_id))

        raw_chunks: Optional[List[str]] = None
        if windowing.include_raw_case_notes:
            raw_chunks = window_case_notes(rows_sorted, cfg)

        ev_windower = EvidenceWindower(cfg)
        evidence_chunks = ev_windower.window_evidence(patient_evidence)

        n_raw = len(raw_chunks) if raw_chunks else 0
        n_ev = len(evidence_chunks) if evidence_chunks else 0
        chunks_used = max(n_raw + n_ev, 1)

        return WindowedPromptChunks(
            evidence_chunk_texts=evidence_chunks,
            raw_case_note_chunk_texts=raw_chunks,
            chunks_used=chunks_used,
        )
