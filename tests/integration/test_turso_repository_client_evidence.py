"""
Integration-style test: ``TursoRepository.upsert_client_summary_row`` persists evidence JSON.

Uses stdlib ``sqlite3`` (no live Turso) with the same ``clients`` column set as the app schema.
"""
from __future__ import annotations

import sqlite3

from app.services.narrative_evidence_storage_codec import NarrativeEvidenceStorageCodec
from app.services.turso_repository import TursoRepository


def _clients_ddl() -> str:
    return """
    CREATE TABLE clients (
        las_id INTEGER PRIMARY KEY,
        gender TEXT NULL,
        ethnicity TEXT NULL,
        religion TEXT NULL,
        lsoa_code TEXT NULL,
        housing_provider TEXT NULL,
        living_status TEXT NULL,
        narrative TEXT NOT NULL,
        narrative_cited TEXT NULL,
        model_used TEXT NOT NULL,
        narrative_evidence_json TEXT NOT NULL DEFAULT '[]'
    )
    """


def test_upsert_persists_narrative_evidence_json() -> None:
    """Repository writes ``narrative_evidence_json``; SELECT returns the same payload."""
    conn = sqlite3.connect(":memory:")
    conn.execute(_clients_ddl())
    repo = TursoRepository(session=conn)
    payload = (
        '[{"snippet":"a","rows":[{"row_id":1,"casenote_date":"2025-01-01T00:00:00",'
        '"casenote_type":"T","dni_type":null}]}]'
    )
    repo.upsert_client_summary_row(
        las_id=99,
        gender="Female",
        ethnicity=None,
        religion=None,
        lsoa_code=None,
        housing_provider=None,
        living_status="alive",
        narrative="N",
        narrative_cited=None,
        model_used="m",
        narrative_evidence_json=payload,
    )
    row = conn.execute(
        "SELECT narrative_evidence_json FROM clients WHERE las_id = ?",
        (99,),
    ).fetchone()
    assert row is not None
    assert row[0] == payload
    decoded = NarrativeEvidenceStorageCodec.from_storage_json(row[0])
    assert len(decoded) == 1
    assert decoded[0].snippet == "a"
    assert decoded[0].rows[0].row_id == 1
