from __future__ import annotations

from functools import lru_cache

from fastapi import Depends

from app.core.evidence_retriever import EvidenceRetriever
from app.services.dni_catalog import DniCatalog
from app.services.ingestion_service import IngestionService
from app.services.llm_service import LlmService
from app.services.summary_service import SummaryService
from app.utils.config import Settings, get_settings
from app.utils.decryptor import ExcelDecryptor


@lru_cache(maxsize=1)
def _settings() -> Settings:
    """Load and cache Settings once per process."""
    return get_settings()


def settings_dep() -> Settings:
    """FastAPI dependency wrapper for Settings."""
    return _settings()


@lru_cache(maxsize=1)
def _excel_decryptor() -> ExcelDecryptor:
    """Create and cache ExcelDecryptor once per process."""
    return ExcelDecryptor(settings=_settings())


def excel_decryptor_dep(settings: Settings = Depends(settings_dep)) -> ExcelDecryptor:
    """FastAPI dependency wrapper for ExcelDecryptor."""
    _ = settings
    return _excel_decryptor()


@lru_cache(maxsize=1)
def _ingestion_service() -> IngestionService:
    """Create and cache IngestionService once per process."""
    return IngestionService(decryptor=_excel_decryptor())


def ingestion_service_dep(settings: Settings = Depends(settings_dep)) -> IngestionService:
    """FastAPI dependency wrapper for IngestionService."""
    _ = settings
    return _ingestion_service()


@lru_cache(maxsize=1)
def _dni_catalog() -> DniCatalog:
    """Load and cache the DNI catalog once per process."""
    s = _settings()
    return DniCatalog.from_csv(s.dni_csv_path)


def dni_catalog_dep(settings: Settings = Depends(settings_dep)) -> DniCatalog:
    """FastAPI dependency wrapper for DniCatalog."""
    _ = settings
    return _dni_catalog()


@lru_cache(maxsize=1)
def _evidence_retriever() -> EvidenceRetriever:
    """Create and cache EvidenceRetriever once per process."""
    s = _settings()
    catalog = _dni_catalog()
    return EvidenceRetriever(
        dni_catalog=catalog,
        max_rows_per_dni_event=s.retriever.max_rows_per_dni_event,
        snippet_char_limit=s.retriever.snippet_char_limit,
        recent_context_rows=s.retriever.recent_context_rows,
    )


def evidence_retriever_dep(settings: Settings = Depends(settings_dep)) -> EvidenceRetriever:
    """FastAPI dependency wrapper for EvidenceRetriever."""
    _ = settings
    return _evidence_retriever()


@lru_cache(maxsize=1)
def _llm_service() -> LlmService:
    """Create and cache LlmService once per process."""
    return LlmService(settings=_settings())


def llm_service_dep(settings: Settings = Depends(settings_dep)) -> LlmService:
    """FastAPI dependency wrapper for LlmService."""
    _ = settings
    return _llm_service()


@lru_cache(maxsize=1)
def _summary_service() -> SummaryService:
    """
    Create and cache SummaryService once per process.

    SummaryService composes ingestion + retrieval + LLM generation into one
    testable unit and keeps the API router thin.
    """
    return SummaryService(
        ingestion=_ingestion_service(),
        retriever=_evidence_retriever(),
        llm=_llm_service(),
    )


def summary_service_dep(settings: Settings = Depends(settings_dep)) -> SummaryService:
    """FastAPI dependency wrapper for SummaryService."""
    _ = settings
    return _summary_service()