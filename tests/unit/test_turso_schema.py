"""Guards for Turso schema SQL splitting (semicolons in comments break ``split(';')``)."""
from __future__ import annotations

from app.db.taxonomy_schema import TAXONOMY_SCHEMA_SQL
from app.db.turso import SCHEMA_SQL


def _first_non_comment_line(sql_fragment: str) -> str:
    for line in sql_fragment.splitlines():
        s = line.strip()
        if not s or s.startswith("--"):
            continue
        return s
    return ""


def test_schema_split_produces_only_pragma_or_create_statements() -> None:
    """Each fragment from naive split must be executable DDL (no orphan comment pieces)."""
    statements = [part.strip() for part in SCHEMA_SQL.split(";") if part.strip()]
    assert len(statements) >= 1
    for stmt in statements:
        first = _first_non_comment_line(stmt).upper()
        assert first.startswith("PRAGMA") or first.startswith(
            "CREATE"
        ), f"Unexpected fragment (check for ';' inside SQL comments): {stmt[:120]!r}"


def test_case_notes_schema_contains_deceased_flag_column() -> None:
    """Schema should persist optional source deceased flags for retrieval/prompting."""
    assert "deceased_flag INTEGER NULL" in SCHEMA_SQL
    assert "considered_disabled INTEGER NULL" in SCHEMA_SQL
    assert "lives_alone_flag INTEGER NULL" in SCHEMA_SQL


def test_clients_schema_contains_narrative_evidence_json() -> None:
    """Clients table stores API-shaped evidence (snippet + cited rows) as JSON text."""
    assert "narrative_evidence_json" in SCHEMA_SQL


def test_clients_schema_contains_living_status() -> None:
    """Clients table stores API ``living_status`` (deceased | alive | unknown)."""
    assert "living_status" in SCHEMA_SQL


def test_taxonomy_schema_split_produces_create_statements() -> None:
    """Taxonomy DDL fragments must be CREATE-only (same semicolon rule as main schema)."""
    statements = [part.strip() for part in TAXONOMY_SCHEMA_SQL.split(";") if part.strip()]
    assert len(statements) >= 6
    for stmt in statements:
        first = _first_non_comment_line(stmt).upper()
        assert first.startswith("CREATE"), f"Unexpected taxonomy fragment: {stmt[:120]!r}"
