from __future__ import annotations

from fastapi import FastAPI

from app.api.routers import router as app_router
from app.utils.config import load_environment

load_environment()

app = FastAPI(
    title="Redcar Long-Term Summary API",
    version="1.0.0",
)

app.include_router(app_router)