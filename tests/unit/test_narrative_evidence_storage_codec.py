"""Unit tests for ``NarrativeEvidenceStorageCodec`` (Turso ``clients`` evidence JSON)."""
from __future__ import annotations

from datetime import datetime, timezone

from app.core.models import NarrativeEvidenceGroup, NarrativeEvidenceRow
from app.services.narrative_evidence_storage_codec import NarrativeEvidenceStorageCodec


def test_roundtrip_preserves_snippet_rows_and_dni_type() -> None:
    """Stored JSON must match API ``evidence`` shape including optional ``dni_type``."""
    groups = [
        NarrativeEvidenceGroup(
            snippet="lung infection",
            rows=[
                NarrativeEvidenceRow(
                    row_id=608,
                    casenote_date=datetime(2020, 8, 17, 15, 49, tzinfo=timezone.utc),
                    casenote_type="Telephone Call (In)",
                    dni_type=None,
                )
            ],
        ),
        NarrativeEvidenceGroup(
            snippet="3rd floor",
            rows=[
                NarrativeEvidenceRow(
                    row_id=615,
                    casenote_date=datetime(2025, 2, 6, 14, 36, tzinfo=timezone.utc),
                    casenote_type="Telephone Call (Out)",
                    dni_type="Transfer",
                )
            ],
        ),
    ]
    raw = NarrativeEvidenceStorageCodec.to_storage_json(groups)
    back = NarrativeEvidenceStorageCodec.from_storage_json(raw)
    assert back == groups


def test_empty_evidence_serializes_to_empty_array() -> None:
    """No groups should persist as JSON ``[]``."""
    raw = NarrativeEvidenceStorageCodec.to_storage_json([])
    assert raw == "[]"
    assert NarrativeEvidenceStorageCodec.from_storage_json(raw) == []


def test_from_storage_json_treats_blank_as_empty() -> None:
    """Legacy or unset column values decode to an empty list."""
    assert NarrativeEvidenceStorageCodec.from_storage_json("") == []
    assert NarrativeEvidenceStorageCodec.from_storage_json("   ") == []
