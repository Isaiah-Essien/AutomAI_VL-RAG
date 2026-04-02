"""Unit tests for client summary upsert to Turso ``clients``."""
from __future__ import annotations

from unittest.mock import MagicMock

from app.core.models import (
    ClientLivingStatus,
    GenerateSummaryResponse,
    NarrativeEvidenceGroup,
    NarrativeEvidenceRow,
    PatientDemographics,
    SummaryPayload,
    SummaryPipelineMetrics,
    SummaryTimings,
)
from app.services.client_summary_persistence import persist_client_summary_if_enabled
from app.services.narrative_evidence_storage_codec import NarrativeEvidenceStorageCodec
from app.utils.config import Settings


def _minimal_response() -> GenerateSummaryResponse:
    evidence = [
        NarrativeEvidenceGroup(
            snippet="Hello world",
            rows=[
                NarrativeEvidenceRow(
                    row_id=1,
                    casenote_date="2020-01-01T12:00:00",
                    casenote_type="Note",
                    dni_type=None,
                )
            ],
        )
    ]
    return GenerateSummaryResponse(
        demographics=PatientDemographics(las_id=42),
        living_status=ClientLivingStatus.unknown,
        timings=SummaryTimings(
            context_seconds=0.1,
            llm_seconds=0.9,
            total_seconds=1.0,
        ),
        pipeline_metrics=SummaryPipelineMetrics(
            source_case_note_rows=5,
            narrative_evidence_groups=1,
            llm_context_chunks_used=1,
        ),
        summary=SummaryPayload(
            narrative="Hello world.",
            model_used="m1",
            narrative_cited="Hello [r1] world.",
        ),
        evidence=evidence,
    )


class TestPersistClientSummaryIfEnabled:
    """Tests for persist_client_summary_if_enabled."""

    def test_skips_when_disabled(self) -> None:
        repo = MagicMock()
        settings = MagicMock(spec=Settings)
        settings.persist_client_summary_to_clients = False
        persist_client_summary_if_enabled(
            repo=repo,
            settings=settings,
            response=_minimal_response(),
        )
        repo.upsert_client_summary_row.assert_not_called()

    def test_calls_upsert_when_enabled(self) -> None:
        repo = MagicMock()
        settings = MagicMock(spec=Settings)
        settings.persist_client_summary_to_clients = True
        response = _minimal_response()
        persist_client_summary_if_enabled(
            repo=repo,
            settings=settings,
            response=response,
        )
        repo.upsert_client_summary_row.assert_called_once()
        kwargs = repo.upsert_client_summary_row.call_args.kwargs
        assert kwargs["las_id"] == 42
        assert kwargs["narrative"] == "Hello world."
        assert kwargs["narrative_cited"] == "Hello [r1] world."
        assert kwargs["model_used"] == "m1"
        assert kwargs["narrative_evidence_json"] == NarrativeEvidenceStorageCodec.to_storage_json(
            response.evidence
        )
        assert kwargs["living_status"] == "unknown"
