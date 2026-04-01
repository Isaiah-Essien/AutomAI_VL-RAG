"""Unit tests for taxonomy tables (sqlite in-memory, no Turso cloud)."""
from __future__ import annotations

import sqlite3

from app.db.taxonomy_constants import TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES
from app.db.taxonomy_repository import TaxonomyRepository
from app.db.taxonomy_schema import TAXONOMY_SCHEMA_SQL


def _memory_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    for part in TAXONOMY_SCHEMA_SQL.split(";"):
        stmt = part.strip()
        if stmt:
            conn.execute(stmt)
    return conn


def test_replace_dni_then_upsert_updates_without_duplicate() -> None:
    conn = _memory_conn()
    tax = TaxonomyRepository(conn)
    n = tax.replace_all_do_not_ignore_events(
        rows=[("Death", "died, deceased", "note1"), ("DOLS", "liberty", "")]
    )
    assert n == 2
    assert tax.list_do_not_ignore_event_names() == ["Death", "DOLS"]

    tax.upsert_do_not_ignore_event(
        event="Death",
        synonyms_keywords_context="updated synonyms",
        notes="note1",
        position=0,
    )
    rows = tax.list_do_not_ignore_rows()
    death = next(r for r in rows if r[0] == "Death")
    assert death[1] == "updated synonyms"


def test_guide_terms_replace_and_upsert() -> None:
    conn = _memory_conn()
    tax = TaxonomyRepository(conn)
    n = tax.replace_all_guide_terms(
        table_name=TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
        rows=[("Clinical Improvement", "improved", "n")],
    )
    assert n == 1
    tax.upsert_guide_term(
        table_name=TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
        item="Clinical Improvement",
        synonyms_keywords_context="new",
        notes="n",
        position=0,
    )
    cur = conn.execute(
        f"SELECT synonyms_keywords_context FROM {TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES}"
    )
    assert cur.fetchone()[0] == "new"
    rows = tax.list_guide_terms_with_synonyms(table_name=TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES)
    assert rows == [("Clinical Improvement", "new")]


def test_invalid_table_name_rejected() -> None:
    conn = _memory_conn()
    tax = TaxonomyRepository(conn)
    try:
        tax.replace_all_guide_terms(
            table_name="not_a_real_table",
            rows=[("x", "", "")],
        )
    except ValueError as exc:
        assert "Unknown taxonomy table" in str(exc)
    else:
        raise AssertionError("expected ValueError")
