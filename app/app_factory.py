from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.deps import _excel_decryptor, _ingestion_service, _langfuse_clients, _llm_service, _settings
from app.api.routers import router as app_router
from app.db.session import session_scope, try_sync
from app.utils.config import load_environment
from app.utils.turso_connection_info import log_turso_connection_at_startup

logger = logging.getLogger(__name__)


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO)


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    _ = request
    errors = exc.errors()

    def has_field(name: str) -> bool:
        for item in errors:
            loc = item.get("loc", ())
            if any(part == name for part in loc):
                return True
        return False

    if has_field("las_ids"):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": "Invalid las_ids. Provide a non-empty list of positive integers."},
        )

    if has_field("las_id"):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": "Invalid las_id. Provide a positive integer."},
        )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": errors},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_environment()
    _setup_logging()

    settings = _settings()
    app.state.settings = settings

    logger.info("Starting Redcar Long-Term Summary API...")
    log_turso_connection_at_startup(settings)

    logger.info("Testing Turso connection...")
    with session_scope(settings) as session:
        session.execute("SELECT 1")
    logger.info("Turso connection successful")

    logger.info("Syncing embedded Turso replica (if configured)...")
    try_sync(settings)

    logger.info("Pre-initializing Excel decryptor...")
    _excel_decryptor()
    logger.info("Excel decryptor ready")

    logger.info("Pre-initializing ingestion service...")
    _ingestion_service()
    logger.info("Ingestion service ready")

    logger.info("Pre-initializing LLM client...")
    _llm_service()
    logger.info("LLM client ready")

    if settings.langfuse_summary_prompt_required:
        if settings.langfuse is None:
            raise RuntimeError(
                "LANGFUSE_SUMMARY_PROMPT_REQUIRED is true but Langfuse is not configured. "
                "Set LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, and LANGFUSE_BASE_URL."
            )
        prompt_client, _ = _langfuse_clients()
        if prompt_client is None:
            raise RuntimeError(
                "LANGFUSE_SUMMARY_PROMPT_REQUIRED is true but the Langfuse prompt client could not "
                "be created. Install the langfuse package, verify credentials, and ensure the "
                "prompt exists at LANGFUSE_SUMMARY_PROMPT_NAME."
            )

    logger.info("Application startup complete")
    yield
    logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    load_environment()
    _setup_logging()

    app = FastAPI(
        title="Redcar Long-Term Summary API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.include_router(app_router)
    return app