"""Derive API-visible living status from structured ``deceased_flag`` on case-note rows."""
from __future__ import annotations

from typing import Sequence

from app.core.models import CaseNoteRow, ClientLivingStatus


class ClientLivingStatusResolver:
    """
    Maps source deceased flags to a coarse ``ClientLivingStatus``.

    Any row with ``deceased_flag is True`` implies deceased; otherwise any explicit ``False``
    implies alive; if all flags are unset, returns ``unknown``.
    """

    @staticmethod
    def from_case_note_rows(rows: Sequence[CaseNoteRow]) -> ClientLivingStatus:
        """Return ``deceased``, ``alive``, or ``unknown`` from loaded case-note rows."""
        if any(r.deceased_flag is True for r in rows):
            return ClientLivingStatus.deceased
        if any(r.deceased_flag is False for r in rows):
            return ClientLivingStatus.alive
        return ClientLivingStatus.unknown
