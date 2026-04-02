from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import libsql

from app.utils.config import Settings

from app.db.taxonomy_schema import TAXONOMY_SCHEMA_SQL

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    source_filename TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_pointer (
    name TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS case_notes (
    dataset_id TEXT NOT NULL,
    row_id INTEGER NOT NULL,
    las_id INTEGER NOT NULL,
    casenote_date TEXT NOT NULL,
    casenote_type TEXT NOT NULL,
    casenote_details TEXT NOT NULL,
    deceased_flag INTEGER NULL,
    considered_disabled INTEGER NULL,
    lives_alone_flag INTEGER NULL,
    created_by_team TEXT NULL,
    gender TEXT NULL,
    ethnicity TEXT NULL,
    religion TEXT NULL,
    lsoa_code TEXT NULL,
    housing_provider TEXT NULL,
    PRIMARY KEY (dataset_id, row_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_case_notes_las_id
    ON case_notes (las_id);

-- DNI lives in ``do_not_ignore_events_always_include_in_summary`` (see taxonomy_schema)

-- Generated summaries (cloud Turso, upsert by las_id)
-- living_status: API ClientLivingStatus — deceased | alive | unknown (from case-note deceased_flag)
-- narrative_evidence_json: JSON array of {snippet, rows[{row_id, casenote_date, casenote_type, dni_type}]}
CREATE TABLE IF NOT EXISTS clients (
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
);
"""


@dataclass(frozen=True)
class TursoClient:
    conn: Any

    def sync(self) -> None:
        if hasattr(self.conn, "sync"):
            self.conn.sync()

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


def _ensure_case_notes_optional_flag_columns(conn: Any) -> None:
    """Add optional case-note structured flag columns for older DBs."""
    try:
        rows = conn.execute("PRAGMA table_info(case_notes)").fetchall()
    except Exception:
        return
    if not rows:
        return
    names = {str(r[1]) for r in rows}
    if "deceased_flag" not in names:
        conn.execute("ALTER TABLE case_notes ADD COLUMN deceased_flag INTEGER NULL")
    if "considered_disabled" not in names:
        conn.execute("ALTER TABLE case_notes ADD COLUMN considered_disabled INTEGER NULL")
    if "lives_alone_flag" not in names:
        conn.execute("ALTER TABLE case_notes ADD COLUMN lives_alone_flag INTEGER NULL")
    conn.commit()


def _ensure_clients_narrative_cited_column(conn: Any) -> None:
    """Add ``narrative_cited`` when upgrading older embedded DBs that lack the column."""
    try:
        rows = conn.execute("PRAGMA table_info(clients)").fetchall()
    except Exception:
        return
    if not rows:
        return
    names = {str(r[1]) for r in rows}
    if "narrative_cited" in names:
        return
    conn.execute("ALTER TABLE clients ADD COLUMN narrative_cited TEXT NULL")
    conn.commit()


def _ensure_clients_narrative_evidence_json_column(conn: Any) -> None:
    """Add ``narrative_evidence_json`` for sentence-level citations (API ``evidence`` shape)."""
    try:
        rows = conn.execute("PRAGMA table_info(clients)").fetchall()
    except Exception:
        return
    if not rows:
        return
    names = {str(r[1]) for r in rows}
    if "narrative_evidence_json" in names:
        return
    conn.execute("ALTER TABLE clients ADD COLUMN narrative_evidence_json TEXT NULL")
    conn.execute(
        "UPDATE clients SET narrative_evidence_json = '[]' "
        "WHERE narrative_evidence_json IS NULL"
    )
    conn.commit()


def _ensure_clients_living_status_column(conn: Any) -> None:
    """Add ``living_status`` (API ``alive`` / ``deceased`` / ``unknown``) for older DBs."""
    try:
        rows = conn.execute("PRAGMA table_info(clients)").fetchall()
    except Exception:
        return
    if not rows:
        return
    names = {str(r[1]) for r in rows}
    if "living_status" in names:
        return
    conn.execute("ALTER TABLE clients ADD COLUMN living_status TEXT NULL")
    conn.execute(
        "UPDATE clients SET living_status = 'unknown' WHERE living_status IS NULL"
    )
    conn.commit()


def _migrate_legacy_dni_events_to_taxonomy(conn: Any) -> None:
    """
    Copy rows from legacy ``dni_events`` into ``do_not_ignore_events_always_include_in_summary``
    then drop the old table so a single DNI source remains.
    """
    from app.db.taxonomy_constants import (
        LEGACY_DNI_TABLE,
        TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY,
    )

    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        [LEGACY_DNI_TABLE],
    ).fetchone()
    if not row:
        return

    n_new = conn.execute(
        f"SELECT COUNT(*) FROM {TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY}"
    ).fetchone()[0]
    if int(n_new or 0) == 0:
        conn.execute(
            f"""
            INSERT INTO {TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY}(
                event, synonyms_keywords_context, notes, position
            )
            SELECT event, '', '', position FROM {LEGACY_DNI_TABLE}
            """
        )
    conn.execute(f"DROP TABLE IF EXISTS {LEGACY_DNI_TABLE}")
    conn.commit()


def _init_schema(conn: Any) -> None:
    # Split on ';' only at statement boundaries — semicolons inside SQL comments break splitting.
    statements = [part.strip() for part in SCHEMA_SQL.split(";") if part.strip()]
    for stmt in statements:
        conn.execute(stmt)
    tax_parts = [part.strip() for part in TAXONOMY_SCHEMA_SQL.split(";") if part.strip()]
    for stmt in tax_parts:
        conn.execute(stmt)
    conn.commit()
    _migrate_legacy_dni_events_to_taxonomy(conn)
    _ensure_case_notes_optional_flag_columns(conn)
    _ensure_clients_narrative_cited_column(conn)
    _ensure_clients_narrative_evidence_json_column(conn)
    _ensure_clients_living_status_column(conn)


def connect_turso(settings: Settings) -> TursoClient:
    url = (settings.turso.database_url or "").strip()
    token = (settings.turso.auth_token or "").strip()
    local = (settings.turso.local_db_path or "").strip()

    if not url:
        raise RuntimeError("Missing required environment variable: TURSO_DATABASE_URL")
    if not token:
        raise RuntimeError("Missing required environment variable: TURSO_AUTH_TOKEN")

    if local:
        conn = libsql.connect(local, sync_url=url, auth_token=token)
    else:
        conn = libsql.connect(url, auth_token=token)

    _init_schema(conn)
    return TursoClient(conn=conn)