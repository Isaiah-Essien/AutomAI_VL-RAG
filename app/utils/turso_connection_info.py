"""Secret-free Turso connection summary for startup logs and health checks."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlparse

from app.utils.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TursoConnectionInfo:
    """How the app reaches Turso (no credentials)."""

    mode: str
    database_host_label: str
    uses_local_replica_file: bool


def _parse_safe_host_from_url(url: str) -> str:
    """Return hostname or region host from a libsql/https URL without exposing secrets."""
    stripped = url.strip()
    if not stripped:
        return "not_configured"
    if stripped.startswith("libsql://"):
        rest = stripped[len("libsql://") :]
        host_part = rest.split("/", 1)[0]
        return host_part or "unknown"
    parsed = urlparse(stripped if "://" in stripped else f"https://{stripped}")
    if parsed.hostname:
        return parsed.hostname
    return "unknown"


def describe_turso_connection(settings: Settings) -> TursoConnectionInfo:
    """
    Describe Turso connection mode for operators.

    Returns:
        TursoConnectionInfo: ``cloud_direct`` when ``TURSO_LOCAL_DB_PATH`` is empty;
        ``embedded_replica`` when a local path is set.
    """
    local = (settings.turso.local_db_path or "").strip()
    url = (settings.turso.database_url or "").strip()
    if local:
        mode = "embedded_replica"
        uses_local = True
    else:
        mode = "cloud_direct"
        uses_local = False
    host = _parse_safe_host_from_url(url)
    return TursoConnectionInfo(
        mode=mode,
        database_host_label=host,
        uses_local_replica_file=uses_local,
    )


def log_turso_connection_at_startup(settings: Settings) -> None:
    """Log which Turso mode is active (cloud direct vs embedded replica)."""
    info = describe_turso_connection(settings)
    logger.info(
        "Turso database: mode=%s host=%s local_replica_file=%s. "
        "Recommended: leave TURSO_LOCAL_DB_PATH empty for direct cloud access.",
        info.mode,
        info.database_host_label,
        info.uses_local_replica_file,
    )
