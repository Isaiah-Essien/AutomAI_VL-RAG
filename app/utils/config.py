from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class LlmSettings:
    """
    LLM runtime configuration (traceable via env).

    Attributes:
        primary_model: Primary model name routed by Vercel AI Gateway.
        fallback_model: Fallback model name used on failure/timeout.
        temperature: Generation temperature.
        max_output_tokens: Max tokens for output.
        primary_timeout_seconds: HTTP timeout for primary model request.
        fallback_timeout_seconds: HTTP timeout for fallback model request.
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

    Attributes:
        max_rows_per_dni_event: Max citations per DNI event evidence item.
        snippet_char_limit: Max character length for evidence snippets.
        recent_context_rows: Number of most recent rows used for current context evidence.
    """
    max_rows_per_dni_event: int
    snippet_char_limit: int
    recent_context_rows: int


@dataclass(frozen=True)
class Settings:
    """
    Application configuration loaded from environment variables.

    Attributes:
        redcar_xlsx_password: Password used to decrypt encrypted XLSX.
        ai_gateway_key: Vercel AI Gateway API key.
        ai_gateway_base_url: Optional base URL for routing.
        dni_csv_path: Filesystem path to DNI CSV file.
        llm: LLM settings.
        retriever: Retriever settings.
    """
    redcar_xlsx_password: str
    ai_gateway_key: str
    ai_gateway_base_url: Optional[str]
    dni_csv_path: str
    llm: LlmSettings
    retriever: RetrieverSettings


def load_environment(dotenv_path: Optional[Path] = None) -> None:
    """
    Load environment variables from a .env file.

    Call exactly once at application startup (in main.py).
    """
    load_dotenv(dotenv_path=dotenv_path)


def _require(name: str) -> str:
    v = os.getenv(name)
    if not v or not v.strip():
        raise RuntimeError(f"Missing required environment variable: {name}")
    return v.strip()


def get_settings() -> Settings:
    """
    Load and validate application settings.

    Raises:
        RuntimeError: If required environment variables are missing or invalid.
    """
    redcar_xlsx_password = _require("REDCAR_XLSX_PASSWORD")
    ai_gateway_key = _require("AI_GATEWAY_KEY")
    dni_csv_path = _require("DNI_CSV_PATH")

    ai_gateway_base_url = os.getenv("AI_GATEWAY_BASE_URL")
    ai_gateway_base_url = ai_gateway_base_url.strip() if ai_gateway_base_url else None

    llm = LlmSettings(
        primary_model=_require("LLM_PRIMARY_MODEL"),
        fallback_model=_require("LLM_FALLBACK_MODEL"),
        temperature=float(_require("LLM_TEMPERATURE")),
        max_output_tokens=int(_require("LLM_MAX_OUTPUT_TOKENS")),
        primary_timeout_seconds=float(_require("LLM_PRIMARY_TIMEOUT_SECONDS")),
        fallback_timeout_seconds=float(_require("LLM_FALLBACK_TIMEOUT_SECONDS")),
    )

    retriever = RetrieverSettings(
        max_rows_per_dni_event=int(_require("RETRIEVER_MAX_ROWS_PER_DNI_EVENT")),
        snippet_char_limit=int(_require("RETRIEVER_SNIPPET_CHAR_LIMIT")),
        recent_context_rows=int(_require("RETRIEVER_RECENT_CONTEXT_ROWS")),
    )

    return Settings(
        redcar_xlsx_password=redcar_xlsx_password,
        ai_gateway_key=ai_gateway_key,
        ai_gateway_base_url=ai_gateway_base_url,
        dni_csv_path=dni_csv_path,
        llm=llm,
        retriever=retriever,
    )