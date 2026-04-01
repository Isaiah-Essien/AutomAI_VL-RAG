from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from app.db.session import session_scope, try_sync
from app.services.ingestion_service import IngestionService
from app.services.turso_repository import TursoRepository
from app.utils.config import Settings, get_settings
from app.utils.decryptor import ExcelDecryptor

load_dotenv()


def _settings_for_case_notes_import() -> Settings:
    """
    Load settings; optionally force direct Turso cloud for this script only.

    Embedded replica + long bulk inserts can hit Hrana ``stream not found`` (404) when the
    server-side stream expires. Set ``CASE_NOTES_IMPORT_DIRECT_CLOUD=1`` to bypass the local
    replica file for imports (writes go straight to Turso cloud).
    """
    base = get_settings()
    flag = (os.getenv("CASE_NOTES_IMPORT_DIRECT_CLOUD") or "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return replace(base, turso=replace(base.turso, local_db_path=""))
    return base


def main() -> None:
    settings = _settings_for_case_notes_import()

    dataset_path = (os.getenv("CASE_NOTES_FILE_PATH") or "").strip()
    if not dataset_path:
        raise RuntimeError("Missing CASE_NOTES_FILE_PATH in .env (path to .xlsx or .csv).")

    local_path = (settings.turso.local_db_path or "").strip()
    embedded = bool(local_path)

    if embedded:
        print(f"[turso] embedded replica mode ON (local_db_path={local_path})")
        print("[turso] reads use local replica; sync refreshes local state")
        print(
            "[turso] tip: if inserts fail with Hrana stream not found, set "
            "CASE_NOTES_IMPORT_DIRECT_CLOUD=1 and re-run (direct cloud for this script only)."
        )
    else:
        print("[turso] direct cloud mode ON (all reads/writes go to Turso cloud)")

    decryptor = ExcelDecryptor(settings=settings)
    ingestion = IngestionService(decryptor=decryptor)

    rows = ingestion.load_case_notes_from_file(dataset_path)
    total_rows = len(rows)
    print(f"[ingestion] rows={total_rows} file={dataset_path}")

    chunk_size = int(os.getenv("CASE_NOTES_IMPORT_CHUNK_SIZE", "200"))
    sync_every_chunks = int(os.getenv("CASE_NOTES_SYNC_EVERY_CHUNKS", "1"))

    source_filename = os.path.basename(dataset_path)

    with session_scope(settings) as session:
        repo = TursoRepository(session=session)

        dataset_id = repo.get_most_recent_dataset_for_source(source_filename=source_filename)
        resume_from_row_id = None

        if dataset_id:
            repo.set_pointer(name="latest", dataset_id=dataset_id)
            resume_from_row_id = repo.get_max_row_id(dataset_id=dataset_id)
            print(f"[dataset] resuming dataset_id={dataset_id} pointer=latest from_row_id={resume_from_row_id}")
        else:
            dataset_id = repo.create_dataset_and_pointer(source_filename=source_filename, pointer_name="latest")
            print(f"[dataset] created dataset_id={dataset_id} pointer=latest")

        try_sync(settings)
        print("[sync] initial sync complete")

        t0 = time.perf_counter()
        last_print = t0
        chunks_done = 0

        def on_chunk_committed(total_inserted: int, chunk_inserted: int) -> None:
            nonlocal last_print, chunks_done
            chunks_done += 1

            if embedded and chunks_done % sync_every_chunks == 0:
                try_sync(settings)

            now = time.perf_counter()
            if now - last_print >= 0.5 or total_inserted == total_rows:
                elapsed = now - t0
                rate = total_inserted / elapsed if elapsed > 0 else 0.0
                print(
                    f"[progress] inserted={total_inserted}/{total_rows} "
                    f"chunk={chunk_inserted} rate={rate:.1f} rows/s"
                )
                last_print = now

        inserted = repo.insert_case_notes_chunked(
            dataset_id=dataset_id,
            rows=rows,
            chunk_size=chunk_size,
            on_chunk_committed=on_chunk_committed,
            resume_from_row_id=resume_from_row_id,
        )

        try_sync(settings)
        print("[sync] final sync complete")

        dt = time.perf_counter() - t0
        print(f"Imported dataset_id={dataset_id}")
        print(f"Rows inserted={inserted}")
        print(f"Elapsed seconds={dt:.2f}")
        print("Pointer updated: latest")


if __name__ == "__main__":
    main()