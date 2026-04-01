from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import settings_dep
from app.core.models import HealthResponse
from app.utils.config import Settings
from app.utils.turso_connection_info import describe_turso_connection

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(settings_dep)) -> HealthResponse:
    """
    Health check endpoint for service monitoring.

    Includes Turso connection mode (cloud direct vs embedded replica) and a
    secret-free database host label.
    """
    info = describe_turso_connection(settings)
    return HealthResponse(
        turso_connection_mode=info.mode,
        turso_database_host=info.database_host_label,
    )