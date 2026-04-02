"""
Serialize ``NarrativeEvidenceGroup`` payloads for Turso ``clients.narrative_evidence_json``.

Wire format matches the summary API ``evidence`` field (snippet + cited rows with ``dni_type``).
"""
from __future__ import annotations

import json
from typing import List, Sequence

from pydantic import TypeAdapter

from app.core.models import NarrativeEvidenceGroup

_JSON_ADAPTER = TypeAdapter(List[NarrativeEvidenceGroup])


class NarrativeEvidenceStorageCodec:
    """
    Converts sentence-aligned evidence to/from JSON stored in ``clients``.

    Uses the same structure as ``GenerateSummaryResponse.evidence`` so round-trips
    match API payloads.
    """

    @staticmethod
    def to_storage_json(evidence: Sequence[NarrativeEvidenceGroup]) -> str:
        """
        Encode evidence groups to a compact JSON array string for SQLite TEXT storage.

        Args:
            evidence: Groups from a completed summary run (order preserved).

        Returns:
            JSON text suitable for ``clients.narrative_evidence_json``.
        """
        payload = [g.model_dump(mode="json") for g in evidence]
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def from_storage_json(raw: str) -> List[NarrativeEvidenceGroup]:
        """
        Decode JSON from ``clients`` back into validated evidence models.

        Args:
            raw: Column value; empty or whitespace is treated as an empty list.

        Returns:
            Parsed groups, or an empty list when ``raw`` is empty.
        """
        if not (raw or "").strip():
            return []
        return _JSON_ADAPTER.validate_json(raw)
