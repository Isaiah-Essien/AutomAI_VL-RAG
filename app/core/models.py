from __future__ import annotations

from datetime import datetime, date
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, ConfigDict, field_validator


class Sex(str, Enum):
    """Normalized sex/gender values where available."""
    male = "Male"
    female = "Female"
    unknown = "Unknown"


class EvidenceCategory(str, Enum):
    """
    Categories of high-salience events and signals.

    Note:
        This enum is intentionally broad and can be extended later.
        DNI event types will be represented via `dni_event_type` fields.
    """
    dni_event = "dni_event"
    safeguarding = "safeguarding"
    legal = "legal"
    medical = "medical"
    placement = "placement"
    care_arrangement = "care_arrangement"
    risk = "risk"
    family_involvement = "family_involvement"
    identity = "identity"
    other = "other"


class CaseNoteRow(BaseModel):
    """
    A single case note row from the source dataset, with stable provenance.

    The `row_id` MUST be stable for backlinking/citations. Use the original
    row index from the decrypted dataframe (or a stable generated id).
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    row_id: int = Field(..., ge=0, description="Stable row identifier for citations.")
    las_id: int = Field(..., description="Client/patient identifier (LAS ID).")

    casenote_date: datetime = Field(..., description="Timestamp of the case note.")
    casenote_type: str = Field(..., min_length=1, description="Case note type.")
    casenote_details: str = Field(..., min_length=1, description="Case note content/details.")

    created_by_team: Optional[str] = Field(
        default=None,
        description="Team that created the entry, if available.",
    )

    # Optional demographics/metadata that may repeat across rows
    gender: Optional[str] = Field(default=None)
    ethnicity: Optional[str] = Field(default=None)
    religion: Optional[str] = Field(default=None)
    lsoa_code: Optional[str] = Field(default=None)
    housing_provider: Optional[str] = Field(default=None)

    @field_validator("casenote_details")
    @classmethod
    def _strip_details(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("casenote_details cannot be empty.")
        return v

    @field_validator("casenote_type")
    @classmethod
    def _strip_type(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("casenote_type cannot be empty.")
        return v


class PatientDemographics(BaseModel):
    """
    Consolidated patient demographic context.

    Note:
        Age is not present in the sample columns. Do not fabricate it.
        If DOB exists in the dataset later, we can add it and compute age.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    las_id: int
    gender: Optional[Sex] = None
    ethnicity: Optional[str] = None
    religion: Optional[str] = None
    lsoa_code: Optional[str] = None
    housing_provider: Optional[str] = None


class Citation(BaseModel):
    """
    A citation that back-links a claim to one or more source rows.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    row_id: int = Field(..., ge=0)
    casenote_date: datetime
    casenote_type: str


class EvidenceItem(BaseModel):
    """
    A single piece of evidence extracted/retrieved from case notes,
    with provenance for backlinking.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: EvidenceCategory
    text_snippet: str = Field(..., min_length=1, description="Short excerpt supporting the claim.")
    citations: List[Citation] = Field(..., min_length=1)

    # If this evidence corresponds to a DNI event, name it exactly as in the DNI CSV.
    dni_event_type: Optional[str] = Field(
        default=None,
        description="If category is dni_event, the DNI event label matched (e.g., 'DOLS').",
    )

    # Optional: machine-readable signals for downstream logic (no assumptions).
    tags: List[str] = Field(default_factory=list)

    @field_validator("text_snippet")
    @classmethod
    def _strip_snippet(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text_snippet cannot be empty.")
        return v

    @field_validator("dni_event_type")
    @classmethod
    def _dni_requires_category(cls, v: Optional[str], info) -> Optional[str]:
        data = info.data
        category = data.get("category")
        if category == EvidenceCategory.dni_event:
            if not v or not v.strip():
                raise ValueError("dni_event_type is required when category is 'dni_event'.")
            return v.strip()
        return None if v is None else v.strip() or None


class TimeWindow(BaseModel):
    """
    A time window used to group notes for longitudinal summarization.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    start: date
    end: date

    @field_validator("end")
    @classmethod
    def _end_after_start(cls, v: date, info) -> date:
        start = info.data.get("start")
        if start and v < start:
            raise ValueError("TimeWindow.end must be >= TimeWindow.start.")
        return v


class WindowSummary(BaseModel):
    """
    A compact summary for a given time window, with citations.
    Used as an intermediate artifact for stable long-term narratives.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    window: TimeWindow
    bullets: List[str] = Field(..., min_length=1, description="1–3 factual bullets for the window.")
    citations: List[Citation] = Field(..., min_length=1)

    @field_validator("bullets")
    @classmethod
    def _bullets_clean(cls, v: List[str]) -> List[str]:
        cleaned = [b.strip() for b in v if b and b.strip()]
        if not cleaned:
            raise ValueError("bullets cannot be empty.")
        return cleaned


class PatientEvidence(BaseModel):
    """
    The retrieval/extraction output for a single patient, before narrative generation.

    This object is the 'Augmentation' payload for the LLM.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    demographics: PatientDemographics
    total_rows: int = Field(..., ge=0)

    # High-priority evidence (DNI + safeguarding + legal + major medical events)
    key_evidence: List[EvidenceItem] = Field(default_factory=list)

    # Optional intermediate window summaries (e.g., 6-month blocks)
    window_summaries: List[WindowSummary] = Field(default_factory=list)

    # Most recent state evidence (last known placement/care/risk) if found
    current_context: List[EvidenceItem] = Field(default_factory=list)


class NarrativeSummary(BaseModel):
    """
    Final narrative summary deliverable, with backlinking and model traceability.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    las_id: int
    narrative: str = Field(..., min_length=1, description="150–220 word narrative summary.")
    citations: List[Citation] = Field(
        ...,
        min_length=1,
        description="All rows referenced by the narrative (backlinking).",
    )
    model_used: str = Field(..., min_length=1, description="The model that generated the narrative.")

    @field_validator("narrative")
    @classmethod
    def _strip_narrative(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("narrative cannot be empty.")
        return v

    @field_validator("model_used")
    @classmethod
    def _strip_model_used(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("model_used cannot be empty.")
        return v



# API Request/Response Models


class GenerateSummaryRequest(BaseModel):
    """
    Request to generate one patient's long-term summary.
    """
    model_config = ConfigDict(extra="forbid")

    las_id: int = Field(..., description="Client/patient identifier (LAS ID).")

    # Optional: override windowing granularity later (default pipeline can ignore if not supported).
    window_months: Optional[int] = Field(
        default=None,
        ge=1,
        le=24,
        description="Optional window size in months for intermediate summarization.",
    )


class GenerateSummaryResponse(BaseModel):
    """
    Response payload for summary generation.
    """
    model_config = ConfigDict(extra="forbid")

    summary: NarrativeSummary
    # Useful for debugging/QA (still production-safe if access-controlled)
    evidence: Optional[PatientEvidence] = None


class HealthResponse(BaseModel):
    """Basic healthcheck response."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str = "ok"
    service: str = "redcar-long-term-summary"
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.utcnow())