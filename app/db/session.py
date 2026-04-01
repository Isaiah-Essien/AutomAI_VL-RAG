from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Generator

from app.db.turso import TursoClient, connect_turso
from app.utils.config import Settings

logger = logging.getLogger(__name__)


@contextmanager
def session_scope(settings: Settings) -> Generator:
    """
    Yield a fresh libsql connection per request / operation.

    In direct-cloud mode:
      - connects straight to TURSO_DATABASE_URL

    In embedded-replica mode:
      - connects to TURSO_LOCAL_DB_PATH with sync_url/auth_token
    """
    client: TursoClient = connect_turso(settings)
    conn = client.conn
    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        client.close()


def try_sync(settings: Settings) -> None:
    """
    Best-effort sync for embedded replicas only.

    In direct-cloud mode this is a no-op.
    """
    local = (settings.turso.local_db_path or "").strip()
    if not local:
        return

    client: TursoClient | None = None
    try:
        client = connect_turso(settings)
        client.sync()
    except Exception as exc:
        logger.warning("Turso sync skipped after failure: %s", exc)
    finally:
        if client is not None:
            client.close()
