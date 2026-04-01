"""Internal types for a single summary generation run (before HTTP mapping)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.core.models import (
    ClientLivingStatus,
    NarrativeEvidenceGroup,
    PatientEvidence,
    SummaryPayload,
    SummaryPipelineMetrics,
    SummaryTimings,
)


@dataclass(frozen=True)
class SummaryRunArtifacts:
    """Structured result of one `_generate_from_patient_rows` execution."""

    patient_evidence: PatientEvidence
    summary: SummaryPayload
    evidence: List[NarrativeEvidenceGroup]
    timings: SummaryTimings
    living_status: ClientLivingStatus
    pipeline_metrics: SummaryPipelineMetrics
