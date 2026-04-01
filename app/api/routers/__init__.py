from __future__ import annotations

from fastapi import APIRouter

from app.api.routers.dataset import router as dataset_router
from app.api.routers.health import router as health_router
from app.api.routers.summary import router as summary_router

router = APIRouter()
router.include_router(health_router)
router.include_router(dataset_router)
router.include_router(summary_router)

__all__ = ["router"]