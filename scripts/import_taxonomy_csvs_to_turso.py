"""
Import DNI + Care Summary Guide Terms CSVs from ``data/`` into Turso (cloud or embedded).

Loads these files when present (paths relative to repo ``data/``):

- DNI: prefers ``Do not ignore events instructions - Always Include  In Summary - DNI (1).csv``,
  else ``dni.csv`` in ``data/`` → ``do_not_ignore_events_always_include_in_summary``
- ``Care Summary Guide Terms - Outcomes.csv`` → ``care_summary_guide_terms_outcomes``
- ``Care Summary Guide Terms - Interventions.csv`` → ``care_summary_guide_terms_interventions``
- ``Care Summary Guide Terms - Risks.csv`` → ``care_summary_guide_terms_risks``
- ``Care Summary Guide Terms - Trends.csv`` → ``care_summary_guide_terms_trends``
- ``Care Summary Guide Terms - Patterns.csv`` → ``care_summary_guide_terms_patterns``

Each table is **replaced** in full from its CSV (no duplicate primary keys). Re-run after editing CSVs.

Usage::

    python scripts/import_taxonomy_csvs_to_turso.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from app.db.session import session_scope, try_sync
from app.db.taxonomy_constants import (
    TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS,
    TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY,
)
from app.db.taxonomy_csv_import import load_do_not_ignore_csv, load_guide_terms_csv
from app.services.turso_repository import TursoRepository
from app.utils.config import get_settings

load_dotenv()

_DATA = Path(__file__).resolve().parent.parent / "data"

# (table_name, filename, loader) — loader: path -> rows (DNI path resolved separately)
_ImportSpec = Tuple[str, str, Callable[[Path], List[Tuple[str, str, str]]]]

_DNI_CSV_PREFERRED = "Do not ignore events instructions - Always Include  In Summary - DNI (1).csv"
_DNI_CSV_FALLBACK = "dni.csv"


def _resolve_dni_csv_path(data_dir: Path) -> Path:
    """Prefer the rich DNI export filename; use ``dni.csv`` when only that exists."""
    preferred = data_dir / _DNI_CSV_PREFERRED
    if preferred.is_file():
        return preferred
    fallback = data_dir / _DNI_CSV_FALLBACK
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"No DNI CSV in {data_dir}. Add {_DNI_CSV_PREFERRED!r} or {_DNI_CSV_FALLBACK!r}."
    )


_IMPORTS: List[_ImportSpec] = [
    (
        TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY,
        _DNI_CSV_PREFERRED,
        load_do_not_ignore_csv,
    ),
    (
        TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
        "Care Summary Guide Terms - Outcomes.csv",
        load_guide_terms_csv,
    ),
    (
        TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS,
        "Care Summary Guide Terms - Interventions.csv",
        load_guide_terms_csv,
    ),
    (
        TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS,
        "Care Summary Guide Terms - Risks.csv",
        load_guide_terms_csv,
    ),
    (
        TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS,
        "Care Summary Guide Terms - Trends.csv",
        load_guide_terms_csv,
    ),
    (
        TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS,
        "Care Summary Guide Terms - Patterns.csv",
        load_guide_terms_csv,
    ),
]


def main() -> None:
    settings = get_settings()

    with session_scope(settings) as _conn:
        repo = TursoRepository(session=_conn)
        tax = repo.taxonomy()

        for table, filename, loader in _IMPORTS:
            if table == TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY:
                path = _resolve_dni_csv_path(_DATA)
            else:
                path = _DATA / filename
                if not path.is_file():
                    raise FileNotFoundError(f"Missing taxonomy CSV: {path}")
            rows = loader(path)
            if table == TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY:
                n = tax.replace_all_do_not_ignore_events(rows=rows)
            else:
                n = tax.replace_all_guide_terms(table_name=table, rows=rows)
            print(f"{table}: {n} rows")

    try_sync(settings)
    print("Sync complete (embedded replica only).")


if __name__ == "__main__":
    main()
