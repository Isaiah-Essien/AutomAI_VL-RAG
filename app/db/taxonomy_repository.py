"""
Read/write taxonomy rows (DNI + Care Summary Guide Terms) in Turso.

Primary keys on ``event`` / ``item`` prevent duplicates; upserts refresh text and position.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

from app.db.taxonomy_constants import (
    TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY,
    VALID_TAXONOMY_TABLES,
)


def _validate_taxonomy_table(table_name: str) -> str:
    if table_name not in VALID_TAXONOMY_TABLES:
        raise ValueError(f"Unknown taxonomy table: {table_name!r}")
    return table_name


@dataclass
class TaxonomyRepository:
    """libsql session wrapper for taxonomy tables (validated table names only)."""

    session: Any

    def list_do_not_ignore_event_names(self) -> List[str]:
        """Ordered event labels for EvidenceRetriever / DniCatalog."""
        cur = self.session.execute(
            f"""
            SELECT event FROM {TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY}
            ORDER BY position ASC
            """
        )
        rows = cur.fetchall() or []
        return [str(r[0]).strip() for r in rows if r and str(r[0]).strip()]

    def list_do_not_ignore_rows(self) -> List[Tuple[str, str, str]]:
        """Return (event, synonyms_keywords_context, notes) ordered by position."""
        cur = self.session.execute(
            f"""
            SELECT event, synonyms_keywords_context, notes
            FROM {TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY}
            ORDER BY position ASC
            """
        )
        rows = cur.fetchall() or []
        out: List[Tuple[str, str, str]] = []
        for r in rows:
            out.append((str(r[0]).strip(), str(r[1] or ""), str(r[2] or "")))
        return out

    def replace_all_do_not_ignore_events(
        self,
        *,
        rows: Sequence[Tuple[str, str, str]],
    ) -> int:
        """
        Replace the entire DNI taxonomy table (full import).

        Args:
            rows: (event, synonyms_keywords_context, notes) in display order; position is row index.

        Returns:
            Number of rows inserted.
        """
        cleaned: List[Tuple[str, str, str]] = []
        seen = set()
        for event, syn, notes in rows:
            ev = (event or "").strip()
            if not ev or ev in seen:
                continue
            seen.add(ev)
            cleaned.append((ev, syn or "", notes or ""))

        self.session.execute(f"DELETE FROM {TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY}")
        self.session.commit()

        if not cleaned:
            return 0

        tbl = TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY
        for idx, (event, syn, notes) in enumerate(cleaned):
            self.session.execute(
                f"""
                INSERT INTO {tbl}(event, synonyms_keywords_context, notes, position)
                VALUES (?, ?, ?, ?)
                """,
                [event, syn, notes, idx],
            )
        self.session.commit()
        return len(cleaned)

    def upsert_do_not_ignore_event(
        self,
        *,
        event: str,
        synonyms_keywords_context: str = "",
        notes: str = "",
        position: int,
    ) -> None:
        """Insert or update one DNI row by canonical ``event`` (no duplicate keys)."""
        ev = (event or "").strip()
        if not ev:
            raise ValueError("event must be non-empty.")
        tbl = TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY
        self.session.execute(
            f"""
            INSERT INTO {tbl}(event, synonyms_keywords_context, notes, position)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(event) DO UPDATE SET
                synonyms_keywords_context = excluded.synonyms_keywords_context,
                notes = excluded.notes,
                position = excluded.position
            """,
            [ev, synonyms_keywords_context or "", notes or "", int(position)],
        )
        self.session.commit()

    def replace_all_guide_terms(
        self,
        *,
        table_name: str,
        rows: Sequence[Tuple[str, str, str]],
    ) -> int:
        """
        Replace one guide-terms table (full CSV import).

        Args:
            table_name: One of ``VALID_TAXONOMY_TABLES`` (guide tables only).
            rows: (item, synonyms_keywords_context, notes); position is row index.
        """
        tbl = _validate_taxonomy_table(table_name)
        if tbl == TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY:
            raise ValueError("Use replace_all_do_not_ignore_events for DNI.")

        cleaned: List[Tuple[str, str, str]] = []
        seen = set()
        for item, syn, notes in rows:
            it = (item or "").strip()
            if not it or it in seen:
                continue
            seen.add(it)
            cleaned.append((it, syn or "", notes or ""))

        self.session.execute(f"DELETE FROM {tbl}")
        self.session.commit()

        if not cleaned:
            return 0

        for idx, (item, syn, notes) in enumerate(cleaned):
            self.session.execute(
                f"""
                INSERT INTO {tbl}(item, synonyms_keywords_context, notes, position)
                VALUES (?, ?, ?, ?)
                """,
                [item, syn, notes, idx],
            )
        self.session.commit()
        return len(cleaned)

    def upsert_guide_term(
        self,
        *,
        table_name: str,
        item: str,
        synonyms_keywords_context: str = "",
        notes: str = "",
        position: int,
    ) -> None:
        """Insert or update one guide-term row (no duplicate ``item``)."""
        tbl = _validate_taxonomy_table(table_name)
        if tbl == TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY:
            raise ValueError("Use upsert_do_not_ignore_event for DNI.")
        it = (item or "").strip()
        if not it:
            raise ValueError("item must be non-empty.")
        self.session.execute(
            f"""
            INSERT INTO {tbl}(item, synonyms_keywords_context, notes, position)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(item) DO UPDATE SET
                synonyms_keywords_context = excluded.synonyms_keywords_context,
                notes = excluded.notes,
                position = excluded.position
            """,
            [it, synonyms_keywords_context or "", notes or "", int(position)],
        )
        self.session.commit()

    def list_guide_term_items(self, *, table_name: str) -> List[str]:
        """Ordered item labels for a guide table."""
        tbl = _validate_taxonomy_table(table_name)
        if tbl == TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY:
            raise ValueError("Use list_do_not_ignore_event_names for DNI.")
        cur = self.session.execute(
            f"SELECT item FROM {tbl} ORDER BY position ASC"
        )
        rows = cur.fetchall() or []
        return [str(r[0]).strip() for r in rows if r and str(r[0]).strip()]

    def list_guide_terms_with_synonyms(
        self,
        *,
        table_name: str,
    ) -> List[Tuple[str, str]]:
        """Ordered (item, synonyms_keywords_context) rows for a guide table."""
        tbl = _validate_taxonomy_table(table_name)
        if tbl == TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY:
            raise ValueError("Use list_do_not_ignore_rows for DNI.")
        cur = self.session.execute(
            f"SELECT item, synonyms_keywords_context FROM {tbl} ORDER BY position ASC"
        )
        rows = cur.fetchall() or []
        out: List[Tuple[str, str]] = []
        for r in rows:
            item = str(r[0] or "").strip()
            if not item:
                continue
            syn = str(r[1] or "").strip()
            out.append((item, syn))
        return out
