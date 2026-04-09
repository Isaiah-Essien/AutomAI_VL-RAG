from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from typing import Any, Generator

from fastapi import Depends, Header, HTTPException, status

from app.core.evidence_retriever import EvidenceRetriever
from app.db.taxonomy_constants import (
    TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS,
    TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS,
)
from app.db.session import session_scope, try_sync
from app.services.dni_catalog import DniCatalog
from app.services.ingestion_service import IngestionService
from app.integrations.langfuse_integration import build_langfuse_clients, parse_langfuse_prompt_identifier
from app.services.llm_service import LlmService
from app.services.summary_service import SummaryService
from app.services.turso_repository import TursoRepository
from app.utils.config import Settings, get_settings
from app.utils.decryptor import ExcelDecryptor

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _settings() -> Settings:
    return get_settings()


def settings_dep() -> Settings:
    return _settings()


def require_admin_key(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    settings: Settings = Depends(settings_dep),
) -> None:
    expected = settings.admin_api_key

    if not x_admin_key or not x_admin_key.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Admin-Key header.",
        )

    if not secrets.compare_digest(x_admin_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid admin key.",
        )


def db_session_dep(settings: Settings = Depends(settings_dep)) -> Generator[Any, None, None]:
    try_sync(settings)
    with session_scope(settings) as session:
        yield session


def turso_repo_dep(session: Any = Depends(db_session_dep)) -> TursoRepository:
    return TursoRepository(session=session)


@lru_cache(maxsize=1)
def _excel_decryptor() -> ExcelDecryptor:
    return ExcelDecryptor(settings=_settings())


def excel_decryptor_dep(settings: Settings = Depends(settings_dep)) -> ExcelDecryptor:
    _ = settings
    return _excel_decryptor()


@lru_cache(maxsize=1)
def _ingestion_service() -> IngestionService:
    return IngestionService(decryptor=_excel_decryptor())


def ingestion_service_dep(settings: Settings = Depends(settings_dep)) -> IngestionService:
    _ = settings
    return _ingestion_service()


def dni_catalog_dep(
    settings: Settings = Depends(settings_dep),
    repo: TursoRepository = Depends(turso_repo_dep),
) -> DniCatalog:
    try:
        return DniCatalog.from_repo(repo)
    except Exception:
        return DniCatalog.from_csv(settings.dni_csv_path)


def guide_terms_dep(repo: TursoRepository = Depends(turso_repo_dep)) -> dict[str, list[str]]:
    """
    Load care-summary guide terms from Turso taxonomy tables.

    Returns empty lists on read errors so summary generation remains available.
    """
    table_names = [
        TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS,
    ]
    out: dict[str, list[str]] = {}
    try:
        tax = repo.taxonomy()
        for table_name in table_names:
            rows = tax.list_guide_terms_with_synonyms(table_name=table_name)
            expanded: list[str] = []
            seen = set()
            for item, synonyms in rows:
                candidates = [item] + [s.strip() for s in (synonyms or "").split(",")]
                for candidate in candidates:
                    if not candidate:
                        continue
                    key = candidate.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    expanded.append(candidate)
            out[table_name] = expanded
    except Exception:
        for table_name in table_names:
            out.setdefault(table_name, [])
    return out


def evidence_retriever_dep(
    settings: Settings = Depends(settings_dep),
    catalog: DniCatalog = Depends(dni_catalog_dep),
    guide_terms_by_table: dict[str, list[str]] = Depends(guide_terms_dep),
) -> EvidenceRetriever:
    return EvidenceRetriever(
        dni_catalog=catalog,
        max_rows_per_dni_event=settings.retriever.max_rows_per_dni_event,
        snippet_char_limit=settings.retriever.snippet_char_limit,
        recent_context_rows=settings.retriever.recent_context_rows,
        guide_terms_by_table=guide_terms_by_table,
    )


@lru_cache(maxsize=1)
def _langfuse_clients() -> tuple:
    settings = _settings()
    prompt_client, _observer = build_langfuse_clients(settings.langfuse)
    lf = settings.langfuse
    if lf is None:
        logger.info(
            "Langfuse not configured: long-term summary user prompts use in-repo RedcarPromptV1 only."
        )
    elif prompt_client is None:
        logger.warning(
            "Langfuse credentials are set but the prompt client failed to initialize; "
            "summaries will use in-repo prompts until this is fixed."
        )
    else:
        folder, title = parse_langfuse_prompt_identifier(lf.summary_prompt_name)
        logger.info(
            "Langfuse prompt client ready: remote prompt is the default for summaries "
            "(folder=%s prompt_title=%s label=%s full_identifier=%s).",
            folder or "(none)",
            title or lf.summary_prompt_name,
            lf.summary_prompt_label,
            lf.summary_prompt_name,
        )
    return prompt_client, _observer


@lru_cache(maxsize=1)
def _llm_service() -> LlmService:
    _, observer = _langfuse_clients()
    return LlmService(settings=_settings(), generation_observer=observer)


def llm_service_dep(settings: Settings = Depends(settings_dep)) -> LlmService:
    _ = settings
    return _llm_service()


def summary_service_dep(
    settings: Settings = Depends(settings_dep),
    repo: TursoRepository = Depends(turso_repo_dep),
    ingestion: IngestionService = Depends(ingestion_service_dep),
    retriever: EvidenceRetriever = Depends(evidence_retriever_dep),
    llm: LlmService = Depends(llm_service_dep),
) -> SummaryService:
    prompt_client, _ = _langfuse_clients()
    return SummaryService(
        ingestion=ingestion,
        retriever=retriever,
        llm=llm,
        turso_repo=repo,
        settings=settings,
        langfuse_prompt_client=prompt_client,
    )
