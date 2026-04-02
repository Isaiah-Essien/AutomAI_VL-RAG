from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, List, Optional, Sequence

from app.core.models import CaseNoteRow
from app.db.taxonomy_repository import TaxonomyRepository


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TursoRepository:
    """
    libsql-backed repository for datasets + case notes + taxonomy (DNI / guide terms).

    Works in:
    - direct cloud mode
    - embedded replica mode
    """

    session: Any

    # ---------- small helpers ----------

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[tuple]:
        cur = self.session.execute(sql, list(params))
        row = cur.fetchone()
        return row

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[tuple]:
        cur = self.session.execute(sql, list(params))
        rows = cur.fetchall()
        return list(rows or [])

    def _execute_many_loop(self, sql: str, payloads: Sequence[Sequence[Any]]) -> None:
        for payload in payloads:
            self.session.execute(sql, list(payload))

    # ---------- Dataset pointers ----------

    def set_pointer(self, *, name: str, dataset_id: str) -> None:
        self.session.execute(
            """
            INSERT INTO dataset_pointer(name, dataset_id)
            VALUES (?, ?)
            ON CONFLICT(name) DO UPDATE SET dataset_id = excluded.dataset_id
            """,
            [name, dataset_id],
        )

    def get_pointer(self, *, name: str) -> Optional[str]:
        row = self._fetchone(
            "SELECT dataset_id FROM dataset_pointer WHERE name = ?",
            [name],
        )
        return str(row[0]) if row else None

    # ---------- Datasets ----------

    def create_dataset_and_pointer(self, *, source_filename: str, pointer_name: str = "latest") -> str:
        dataset_id = str(uuid.uuid4())
        self.session.execute(
            """
            INSERT INTO datasets(dataset_id, source_filename, created_at)
            VALUES (?, ?, ?)
            """,
            [dataset_id, source_filename, _utc_now_iso()],
        )
        self.set_pointer(name=pointer_name, dataset_id=dataset_id)
        return dataset_id

    def get_most_recent_dataset_for_source(self, *, source_filename: str) -> Optional[str]:
        row = self._fetchone(
            """
            SELECT dataset_id
            FROM datasets
            WHERE source_filename = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            [source_filename],
        )
        return str(row[0]) if row else None

    # ---------- Case notes ----------

    def get_max_row_id(self, *, dataset_id: str) -> int:
        row = self._fetchone(
            "SELECT MAX(row_id) FROM case_notes WHERE dataset_id = ?",
            [dataset_id],
        )
        if not row or row[0] is None:
            return -1
        return int(row[0])

    def patient_has_rows(self, *, dataset_id: str, las_id: int) -> bool:
        row = self._fetchone(
            """
            SELECT 1
            FROM case_notes
            WHERE dataset_id = ? AND las_id = ?
            LIMIT 1
            """,
            [dataset_id, int(las_id)],
        )
        return row is not None

    def list_distinct_las_ids(self, *, dataset_id: str) -> List[int]:
        """
        Return every distinct LAS ID that has at least one row in ``case_notes``
        for the given dataset.
        """
        rows = self._fetchall(
            """
            SELECT DISTINCT las_id
            FROM case_notes
            WHERE dataset_id = ?
            ORDER BY las_id ASC
            """,
            [dataset_id],
        )
        return [int(r[0]) for r in rows]

    def list_client_las_ids(self) -> List[int]:
        """
        Return every ``las_id`` present in the ``clients`` table (generated summaries).

        For LAS IDs that have case notes but no summary row yet, use ``list_distinct_las_ids``.
        """
        rows = self._fetchall(
            "SELECT las_id FROM clients ORDER BY las_id ASC",
            (),
        )
        return [int(r[0]) for r in rows]

    def upsert_client_summary_row(
        self,
        *,
        las_id: int,
        gender: Optional[str],
        ethnicity: Optional[str],
        religion: Optional[str],
        lsoa_code: Optional[str],
        housing_provider: Optional[str],
        living_status: str,
        narrative: str,
        narrative_cited: Optional[str],
        model_used: str,
        narrative_evidence_json: str,
    ) -> None:
        """
        Insert or replace one row in ``clients`` (primary key ``las_id``).

        ``narrative`` is citation-clean; ``narrative_cited`` stores inline [rN] text when set.
        ``living_status`` matches API values: deceased, alive, unknown.
        ``narrative_evidence_json`` stores the API-shaped ``evidence`` array (snippet + cited rows).
        """
        self.session.execute(
            """
            INSERT INTO clients(
                las_id, gender, ethnicity, religion, lsoa_code, housing_provider,
                living_status,
                narrative, narrative_cited, model_used, narrative_evidence_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(las_id) DO UPDATE SET
                gender = excluded.gender,
                ethnicity = excluded.ethnicity,
                religion = excluded.religion,
                lsoa_code = excluded.lsoa_code,
                housing_provider = excluded.housing_provider,
                living_status = excluded.living_status,
                narrative = excluded.narrative,
                narrative_cited = excluded.narrative_cited,
                model_used = excluded.model_used,
                narrative_evidence_json = excluded.narrative_evidence_json
            """,
            [
                int(las_id),
                gender,
                ethnicity,
                religion,
                lsoa_code,
                housing_provider,
                living_status,
                narrative,
                narrative_cited,
                model_used,
                narrative_evidence_json,
            ],
        )
        self.session.commit()

    def insert_case_notes_chunked(
        self,
        *,
        dataset_id: str,
        rows: Sequence[CaseNoteRow],
        chunk_size: int = 200,
        on_chunk_committed: Optional[Callable[[int, int], None]] = None,
        resume_from_row_id: Optional[int] = None,
    ) -> int:
        if not rows:
            return 0

        insert_sql = """
            INSERT OR IGNORE INTO case_notes(
                dataset_id,
                row_id,
                las_id,
                casenote_date,
                casenote_type,
                casenote_details,
                deceased_flag,
                considered_disabled,
                lives_alone_flag,
                created_by_team,
                gender,
                ethnicity,
                religion,
                lsoa_code,
                housing_provider
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        total = 0
        batch: List[List[Any]] = []

        for r in rows:
            if resume_from_row_id is not None and r.row_id <= resume_from_row_id:
                continue

            batch.append(
                [
                    dataset_id,
                    int(r.row_id),
                    int(r.las_id),
                    r.casenote_date.isoformat(),
                    r.casenote_type,
                    r.casenote_details,
                    (1 if r.deceased_flag is True else 0 if r.deceased_flag is False else None),
                    (1 if r.considered_disabled is True else 0 if r.considered_disabled is False else None),
                    (1 if r.lives_alone_flag is True else 0 if r.lives_alone_flag is False else None),
                    r.created_by_team,
                    r.gender,
                    r.ethnicity,
                    r.religion,
                    r.lsoa_code,
                    r.housing_provider,
                ]
            )

            if len(batch) >= chunk_size:
                self._execute_many_loop(insert_sql, batch)
                self.session.commit()
                total += len(batch)
                if on_chunk_committed:
                    on_chunk_committed(total, len(batch))
                batch = []

        if batch:
            self._execute_many_loop(insert_sql, batch)
            self.session.commit()
            total += len(batch)
            if on_chunk_committed:
                on_chunk_committed(total, len(batch))

        return total

    def fetch_patient_rows(self, *, dataset_id: str, las_id: int) -> List[CaseNoteRow]:
        rows = self._fetchall(
            """
            SELECT
                row_id,
                las_id,
                casenote_date,
                casenote_type,
                casenote_details,
                deceased_flag,
                considered_disabled,
                lives_alone_flag,
                created_by_team,
                gender,
                ethnicity,
                religion,
                lsoa_code,
                housing_provider
            FROM case_notes
            WHERE dataset_id = ? AND las_id = ?
            ORDER BY casenote_date ASC, row_id ASC
            """,
            [dataset_id, int(las_id)],
        )

        out: List[CaseNoteRow] = []
        for row in rows:
            out.append(
                CaseNoteRow(
                    row_id=int(row[0]),
                    las_id=int(row[1]),
                    casenote_date=datetime.fromisoformat(str(row[2])),
                    casenote_type=str(row[3]),
                    casenote_details=str(row[4]),
                    deceased_flag=(bool(int(row[5])) if row[5] is not None else None),
                    considered_disabled=(bool(int(row[6])) if row[6] is not None else None),
                    lives_alone_flag=(bool(int(row[7])) if row[7] is not None else None),
                    created_by_team=(str(row[8]) if row[8] is not None else None),
                    gender=(str(row[9]) if row[9] is not None else None),
                    ethnicity=(str(row[10]) if row[10] is not None else None),
                    religion=(str(row[11]) if row[11] is not None else None),
                    lsoa_code=(str(row[12]) if row[12] is not None else None),
                    housing_provider=(str(row[13]) if row[13] is not None else None),
                )
            )
        return out

    # ---------- DNI + taxonomy (tables in ``app.db.taxonomy_constants``) ----------

    def taxonomy(self) -> TaxonomyRepository:
        """Read/write DNI and Care Summary Guide Terms rows (upsert-safe)."""
        return TaxonomyRepository(self.session)

    def replace_dni_events(self, *, events: Iterable[str]) -> int:
        """Replace all DNI events with labels only (synonyms/notes cleared)."""
        cleaned: List[str] = []
        seen = set()
        for e in events:
            s = (e or "").strip()
            if not s or s in seen:
                continue
            cleaned.append(s)
            seen.add(s)
        rows = [(e, "", "") for e in cleaned]
        return self.taxonomy().replace_all_do_not_ignore_events(rows=rows)

    def list_dni_events(self) -> List[str]:
        return self.taxonomy().list_do_not_ignore_event_names()
