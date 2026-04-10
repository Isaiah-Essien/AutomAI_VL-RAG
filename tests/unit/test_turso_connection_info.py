"""Unit tests for Turso connection mode description (no live DB)."""
from __future__ import annotations

from app.utils.config import (
    LlmSettings,
    RetrieverSettings,
    Settings,
    TursoSettings,
)
from app.utils.windowing_preprocessing_config import default_windowing_settings
from app.api.routers.health import health_check
from app.utils.turso_connection_info import _parse_safe_host_from_url, describe_turso_connection


def _minimal_settings(turso: TursoSettings) -> Settings:
    return Settings(
        redcar_xlsx_password="x",
        ai_gateway_key="x",
        ai_gateway_base_url=None,
        dni_csv_path="./data/dni.csv",
        admin_api_key="k",
        llm=LlmSettings(
            primary_model="m",
            fallback_model="m2",
            temperature=0.2,
            max_output_tokens=100,
            primary_timeout_seconds=1.0,
            fallback_timeout_seconds=2.0,
        ),
        retriever=RetrieverSettings(
            max_rows_per_dni_event=2,
            snippet_char_limit=100,
            recent_context_rows=3,
        ),
        windowing=default_windowing_settings(
            enabled=False,
            max_chars_per_chunk=1000,
            overlap_chars=0,
            max_llm_chunks=1,
        ),
        turso=turso,
        default_dataset_id="latest",
        summary_batch_max_patients=None,
        persist_client_summary_to_clients=True,
        summary_profile_long_gap_days=180,
        langfuse_summary_prompt_required=False,
        langfuse=None,
    )


def test_cloud_direct_when_local_path_empty() -> None:
    turso = TursoSettings(
        database_url="libsql://region-abc-xyz.turso.io",
        auth_token="t",
        local_db_path="",
    )
    info = describe_turso_connection(_minimal_settings(turso))
    assert info.mode == "cloud_direct"
    assert info.uses_local_replica_file is False
    assert info.database_host_label == "region-abc-xyz.turso.io"


def test_embedded_replica_when_local_path_set() -> None:
    turso = TursoSettings(
        database_url="libsql://region-abc-xyz.turso.io",
        auth_token="t",
        local_db_path="./data/turso.db",
    )
    info = describe_turso_connection(_minimal_settings(turso))
    assert info.mode == "embedded_replica"
    assert info.uses_local_replica_file is True


def test_parse_libsql_host_strips_path() -> None:
    assert _parse_safe_host_from_url("libsql://my-host.turso.io/dbname") == "my-host.turso.io"


def test_parse_empty_url() -> None:
    assert _parse_safe_host_from_url("") == "not_configured"


def test_health_endpoint_surfaces_turso_mode() -> None:
    turso = TursoSettings(
        database_url="libsql://region-abc-xyz.turso.io",
        auth_token="t",
        local_db_path="",
    )
    resp = health_check(settings=_minimal_settings(turso))
    assert resp.turso_connection_mode == "cloud_direct"
    assert resp.turso_database_host == "region-abc-xyz.turso.io"
