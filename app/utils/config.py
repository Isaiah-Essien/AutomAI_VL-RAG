from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from app.utils.windowing_defaults import WindowingDefaultValues, WindowingEnvKeys


@dataclass(frozen=True)
class LlmSettings:
    """
    LLM runtime configuration (traceable via env).
    """
    primary_model: str
    fallback_model: str
    temperature: float
    max_output_tokens: int
    primary_timeout_seconds: float
    fallback_timeout_seconds: float


@dataclass(frozen=True)
class RetrieverSettings:
    """
    Retrieval settings for evidence construction (traceable via env).
    """
    max_rows_per_dni_event: int
    snippet_char_limit: int
    recent_context_rows: int


@dataclass(frozen=True)
class WindowingSettings:
    """
    Windowing/chunking settings for LLM context (traceable via env).

    Production loads **always** use chunking + raw case-note inclusion; ``WINDOWING_ENABLED``
    and ``WINDOWING_INCLUDE_RAW_CASE_NOTES`` env toggles are **ignored** (always treated as
    on) so summaries do not silently fall back to a single short prompt that drops timeline
    coverage. Evaluation code may still construct ``WindowingSettings(enabled=False)`` for A/B
    experiments only.

    Chunk overlap is ``overlap_chars`` (``OVERLAP_CHARS``). ``hard_max_event_chars``
    caps one serialized raw line; optional ``max_detail_chars_per_event`` truncates
    ``casenote_details`` before JSON (unset = full text within the hard cap).
    """
    enabled: bool
    max_chars_per_chunk: int
    overlap_chars: int
    max_llm_chunks: int
    include_raw_case_notes: bool
    hard_max_event_chars: int
    max_detail_chars_per_event: Optional[int]


@dataclass(frozen=True)
class LangfuseSettings:
    """
    Langfuse observability and prompt management (optional).

    Enabled when ``LANGFUSE_SECRET_KEY``, ``LANGFUSE_PUBLIC_KEY``, and
    ``LANGFUSE_BASE_URL`` are all set.

    ``summary_prompt_name`` is ``prompt_folder/prompt_title`` (text before the first
    ``/`` is the Langfuse folder; the remainder is the prompt name), e.g.
    ``autom-ai-vectorless-rag/llm-prompt``.
    """

    secret_key: str
    public_key: str
    host: str
    summary_prompt_name: str
    summary_prompt_label: str


@dataclass(frozen=True)
class TursoSettings:
    """
    Turso/libSQL connection settings.

    - If ``local_db_path`` is empty (recommended default), connect directly to
      Turso cloud: ``libsql.connect(database_url, auth_token=...)``.

    - If ``local_db_path`` is set, use embedded replica mode (local file +
      background sync): ``libsql.connect(local_db_path, sync_url=database_url, ...)``.
    """
    database_url: str
    auth_token: str
    local_db_path: str


@dataclass(frozen=True)
class Settings:
    """
    Application configuration loaded from environment variables.
    """
    redcar_xlsx_password: str
    ai_gateway_key: str
    ai_gateway_base_url: Optional[str]
    dni_csv_path: str
    admin_api_key: str

    llm: LlmSettings
    retriever: RetrieverSettings
    windowing: WindowingSettings

    # Turso
    turso: TursoSettings

    # Dataset pointer name to use when caller only provides las_id
    default_dataset_id: str

    # POST /summary/batch: optional server cap (None = no cap; use X-Max-Patients only if set)
    summary_batch_max_patients: Optional[int]

    # Upsert generated narrative + demographics into Turso ``clients`` (las_id PK)
    persist_client_summary_to_clients: bool

    # Prepare-phase: calendar gap (days) between notes at or above this is called out in prompts
    summary_profile_long_gap_days: int

    # When true, summary user prompts must compile from Langfuse (no in-repo fallback).
    langfuse_summary_prompt_required: bool

    # Langfuse (optional): traces, token usage, remote prompt versions
    langfuse: Optional[LangfuseSettings]


def load_environment(dotenv_path: Optional[Path] = None) -> None:
    """
    Load environment variables from a .env file.

    Called once at application startup (in main.py).
    """
    load_dotenv(dotenv_path=dotenv_path)


def _require(name: str) -> str:
    v = os.getenv(name)
    if not v or not v.strip():
        raise RuntimeError(f"Missing required environment variable: {name}")
    return v.strip()


def _optional(name: str) -> Optional[str]:
    v = os.getenv(name)
    if not v:
        return None
    v = v.strip()
    return v or None


def _optional_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if not v or not v.strip():
        return default
    try:
        return int(v.strip())
    except ValueError:
        return default


def _optional_positive_int_or_none(name: str) -> Optional[int]:
    """
    Positive int from env, or None if unset / non-positive / invalid.

    None means "no limit" for optional caps (e.g. batch summary size).
    """
    v = os.getenv(name)
    if not v or not v.strip():
        return None
    try:
        n = int(v.strip())
        return None if n <= 0 else n
    except ValueError:
        return None


def _langfuse_settings_from_env() -> Optional[LangfuseSettings]:
    sk = (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()
    pk = (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip()
    host = (os.getenv("LANGFUSE_BASE_URL") or "").strip().rstrip("/")
    if not (sk and pk and host):
        return None
    name = (
        os.getenv("LANGFUSE_SUMMARY_PROMPT_NAME") or "autom-ai-vectorless-rag/llm-prompt"
    ).strip()
    label = (os.getenv("LANGFUSE_PROMPT_LABEL") or "production").strip()
    return LangfuseSettings(
        secret_key=sk,
        public_key=pk,
        host=host,
        summary_prompt_name=name,
        summary_prompt_label=label,
    )


def _optional_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if not v or not v.strip():
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def get_settings() -> Settings:
    # Core
    redcar_xlsx_password = _require("REDCAR_XLSX_PASSWORD")
    ai_gateway_key = _require("AI_GATEWAY_KEY")
    ai_gateway_base_url = _optional("AI_GATEWAY_BASE_URL")
    dni_csv_path = _require("DNI_CSV_PATH")
    admin_api_key = _require("ADMIN_API_KEY")

    # LLM
    llm = LlmSettings(
        primary_model=_require("LLM_PRIMARY_MODEL"),
        fallback_model=_require("LLM_FALLBACK_MODEL"),
        temperature=float(_require("LLM_TEMPERATURE")),
        max_output_tokens=int(_require("LLM_MAX_OUTPUT_TOKENS")),
        primary_timeout_seconds=float(_require("LLM_PRIMARY_TIMEOUT_SECONDS")),
        fallback_timeout_seconds=float(_require("LLM_FALLBACK_TIMEOUT_SECONDS")),
    )

    # Retriever
    retriever = RetrieverSettings(
        max_rows_per_dni_event=int(_require("RETRIEVER_MAX_ROWS_PER_DNI_EVENT")),
        snippet_char_limit=int(_require("RETRIEVER_SNIPPET_CHAR_LIMIT")),
        recent_context_rows=int(_require("RETRIEVER_RECENT_CONTEXT_ROWS")),
    )

    # Windowing: always on in production (WINDOWING_* disable flags are ignored; see WindowingSettings)
    windowing = WindowingSettings(
        enabled=True,
        max_chars_per_chunk=_optional_int(
            WindowingEnvKeys.MAX_CHARS_PER_CHUNK,
            WindowingDefaultValues.MAX_CHARS_PER_CHUNK,
        ),
        overlap_chars=_optional_int(
            WindowingEnvKeys.OVERLAP_CHARS,
            WindowingDefaultValues.OVERLAP_CHARS,
        ),
        max_llm_chunks=_optional_int(
            WindowingEnvKeys.MAX_LLM_CHUNKS,
            WindowingDefaultValues.MAX_LLM_CHUNKS,
        ),
        include_raw_case_notes=True,
        hard_max_event_chars=_optional_int(
            WindowingEnvKeys.HARD_MAX_EVENT_CHARS,
            WindowingDefaultValues.HARD_MAX_EVENT_CHARS,
        ),
        max_detail_chars_per_event=_optional_positive_int_or_none(
            WindowingEnvKeys.MAX_DETAIL_CHARS_PER_EVENT,
        ),
    )

    # Turso
    turso = TursoSettings(
        database_url=_require("TURSO_DATABASE_URL"),
        auth_token=_require("TURSO_AUTH_TOKEN"),
        local_db_path=(os.getenv("TURSO_LOCAL_DB_PATH") or "").strip(),
    )

    default_dataset_id = (os.getenv("DEFAULT_DATASET_ID") or "latest").strip() or "latest"

    summary_batch_max_patients = _optional_positive_int_or_none("SUMMARY_BATCH_MAX_PATIENTS")

    persist_client_summary_to_clients = _optional_bool("PERSIST_CLIENT_SUMMARY_TO_CLIENTS", True)

    summary_profile_long_gap_days = _optional_int("SUMMARY_PROFILE_LONG_GAP_DAYS", 180)
    if summary_profile_long_gap_days < 1:
        summary_profile_long_gap_days = 180

    langfuse = _langfuse_settings_from_env()

    langfuse_summary_prompt_required = _optional_bool("LANGFUSE_SUMMARY_PROMPT_REQUIRED", False)

    return Settings(
        redcar_xlsx_password=redcar_xlsx_password,
        ai_gateway_key=ai_gateway_key,
        ai_gateway_base_url=ai_gateway_base_url,
        dni_csv_path=dni_csv_path,
        admin_api_key=admin_api_key,
        llm=llm,
        retriever=retriever,
        windowing=windowing,
        turso=turso,
        default_dataset_id=default_dataset_id,
        summary_batch_max_patients=summary_batch_max_patients,
        persist_client_summary_to_clients=persist_client_summary_to_clients,
        summary_profile_long_gap_days=summary_profile_long_gap_days,
        langfuse_summary_prompt_required=langfuse_summary_prompt_required,
        langfuse=langfuse,
    )
