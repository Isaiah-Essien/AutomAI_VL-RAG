from __future__ import annotations

from fastapi import APIRouter

from app.core.models import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """
    Health check endpoint for service monitoring.
    """
    return HealthResponse()