"""
Persist generated summaries into Turso ``clients`` (upsert by ``las_id``).
"""
from __future__ import annotations

import logging

from app.core.models import GenerateSummaryResponse
from app.services.narrative_evidence_storage_codec import NarrativeEvidenceStorageCodec
from app.services.turso_repository import TursoRepository
from app.utils.config import Settings

logger = logging.getLogger(__name__)


def persist_client_summary_if_enabled(
    *,
    repo: TursoRepository,
    settings: Settings,
    response: GenerateSummaryResponse,
) -> None:
    """
    Upsert demographics, ``living_status``, summary text, and narrative evidence JSON into
    ``clients`` when ``PERSIST_CLIENT_SUMMARY_TO_CLIENTS`` is true.
    """
    if not settings.persist_client_summary_to_clients:
        return
    d = response.demographics
    gender_str = d.gender.value if d.gender is not None else None
    evidence_json = NarrativeEvidenceStorageCodec.to_storage_json(response.evidence)
    try:
        repo.upsert_client_summary_row(
            las_id=d.las_id,
            gender=gender_str,
            ethnicity=d.ethnicity,
            religion=d.religion,
            lsoa_code=d.lsoa_code,
            housing_provider=d.housing_provider,
            living_status=response.living_status.value,
            narrative=response.summary.narrative,
            narrative_cited=response.summary.narrative_cited,
            model_used=response.summary.model_used,
            narrative_evidence_json=evidence_json,
        )
    except Exception:
        logger.exception("Failed to upsert clients row for las_id=%s", d.las_id)
