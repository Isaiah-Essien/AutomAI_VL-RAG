"""
Import DNI events from CSV into Turso (``do_not_ignore_events_always_include_in_summary``).

Uses ``DNI_CSV_PATH`` from the environment (rich DNI file with synonyms recommended).
Falls back to the default filename under ``data/`` when the env path is missing.

For a **full** taxonomy import (DNI + all guide term files), use::

    python scripts/import_taxonomy_csvs_to_turso.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from app.db.session import session_scope, try_sync
from app.db.taxonomy_csv_import import load_do_not_ignore_csv
from app.services.turso_repository import TursoRepository
from app.utils.config import get_settings

load_dotenv()

_DEFAULT_DNI_RELATIVE = (
    "data/dni.csv"
)


def _resolve_dni_path(settings_path: str) -> Path:
    p = Path(settings_path)
    if p.is_file():
        return p.resolve()
    root = Path(__file__).resolve().parent.parent
    fallback = root / _DEFAULT_DNI_RELATIVE
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"DNI CSV not found at {settings_path!r} or {fallback}"
    )


def main() -> None:
    settings = get_settings()
    path = _resolve_dni_path(settings.dni_csv_path)
    rows = load_do_not_ignore_csv(path)

    with session_scope(settings) as session:
        repo = TursoRepository(session=session)
        n = repo.taxonomy().replace_all_do_not_ignore_events(rows=rows)

    try_sync(settings)
    print(f"Imported {n} DNI rows from {path}.")
    print("Sync complete (embedded replica only).")


if __name__ == "__main__":
    main()
