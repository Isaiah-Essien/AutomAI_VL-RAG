from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Sex(str, Enum):
    """Normalized sex/gender values where available."""
    male = "Male"
    female = "Female"
    unknown = "Unknown"


class ClientLivingStatus(str, Enum):
    """
    Coarse living status from structured case-note ``deceased_flag`` values.

    ``unknown`` means no explicit true/false flag was present on loaded rows.
    """
    deceased = "deceased"
    alive = "alive"
    unknown = "unknown"


class EvidenceCategory(str, Enum):
    """
    Categories of high-salience events and signals.

    Note:
        DNI event types are represented via `dni_event_type`.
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

    The `row_id` MUST be stable for backlinking/citations.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    row_id: int = Field(..., ge=0, description="Stable row identifier for citations.")
    las_id: int = Field(..., description="Client/patient identifier (LAS ID).")

    casenote_date: datetime = Field(..., description="Timestamp of the case note.")
    casenote_type: str = Field(..., min_length=1, description="Case note type.")
    casenote_details: str = Field(..., min_length=1, description="Case note content/details.")

    created_by_team: Optional[str] = Field(default=None)
    deceased_flag: Optional[bool] = Field(
        default=None,
        description="Optional source-system deceased indicator (True/False) when provided.",
    )
    considered_disabled: Optional[bool] = Field(
        default=None,
        description="Optional source-system disability flag (True/False) when provided.",
    )
    lives_alone_flag: Optional[bool] = Field(
        default=None,
        description="Optional source-system lives-alone flag (True/False) when provided.",
    )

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
        Do not fabricate age/DOB.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)

    las_id: int
    gender: Optional[Sex] = None
    ethnicity: Optional[str] = None
    religion: Optional[str] = None
    lsoa_code: Optional[str] = None
    housing_provider: Optional[str] = None


class Citation(BaseModel):
    """A citation that back-links a claim to one or more source rows."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    row_id: int = Field(..., ge=0)
    casenote_date: datetime
    casenote_type: str


class EvidenceItem(BaseModel):
    """Evidence extracted/retrieved from case notes, with provenance."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: EvidenceCategory
    text_snippet: str = Field(..., min_length=1)
    citations: List[Citation] = Field(..., min_length=1)

    dni_event_type: Optional[str] = Field(default=None)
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
        category = info.data.get("category")
        if category == EvidenceCategory.dni_event:
            if not v or not v.strip():
                raise ValueError("dni_event_type is required when category is 'dni_event'.")
            return v.strip()
        return None if v is None else (v.strip() or None)


class TimeWindow(BaseModel):
    """A time window used to group notes for longitudinal summarization."""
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
    """Intermediate window summary with citations."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    window: TimeWindow
    bullets: List[str] = Field(..., min_length=1)
    citations: List[Citation] = Field(..., min_length=1)

    @field_validator("bullets")
    @classmethod
    def _bullets_clean(cls, v: List[str]) -> List[str]:
        cleaned = [b.strip() for b in v if b and b.strip()]
        if not cleaned:
            raise ValueError("bullets cannot be empty.")
        return cleaned


class PatientEvidence(BaseModel):
    """Retriever output for a single patient, before narrative generation."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    demographics: PatientDemographics
    total_rows: int = Field(..., ge=0)

    key_evidence: List[EvidenceItem] = Field(default_factory=list)
    window_summaries: List[WindowSummary] = Field(default_factory=list)
    current_context: List[EvidenceItem] = Field(default_factory=list)


class SummaryPayload(BaseModel):
    """Summary deliverable payload."""
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    narrative: str = Field(..., min_length=1, description="Narrative summary.")
    model_used: str = Field(..., min_length=1, description="Model name used for the summary.")
    narrative_cited: Optional[str] = Field(
        default=None,
        description="Same narrative with inline [rN] citations (before cleaning); persisted to Turso clients.",
    )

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


class NarrativeEvidenceRow(BaseModel):
    """A single cited source row attached to a narrative evidence item."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    row_id: int = Field(..., ge=0)
    casenote_date: datetime
    casenote_type: str = Field(..., min_length=1)
    dni_type: Optional[str] = Field(default=None)

    @field_validator("casenote_type")
    @classmethod
    def _strip_type(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("casenote_type cannot be empty.")
        return v

    @field_validator("dni_type")
    @classmethod
    def _strip_dni_type(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = v.strip()
        return s or None


class NarrativeEvidenceGroup(BaseModel):
    """Sentence-aligned evidence with a short highlight snippet and nested rows."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    snippet: str = Field(
        ...,
        min_length=1,
        description="Short citation-aligned phrase from the cited sentence (capped by retriever limit).",
    )
    rows: List[NarrativeEvidenceRow] = Field(..., min_length=1)

    @field_validator("snippet")
    @classmethod
    def _strip_snippet(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("snippet cannot be empty.")
        return v


class GenerateSummaryRequest(BaseModel):
    """Request to generate one patient's long-term summary."""
    model_config = ConfigDict(extra="forbid")

    las_id: int = Field(..., description="Client/patient identifier (LAS ID).")
    window_months: Optional[int] = Field(default=None, ge=1, le=24)


class SummaryTimings(BaseModel):
    """Wall-clock timings for the summary request (seconds only)."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_seconds: float = Field(
        ...,
        ge=0.0,
        description="End-to-end time for the full request path.",
    )
    llm_seconds: float = Field(
        ...,
        ge=0.0,
        description="Time spent waiting on LLM API calls only.",
    )
    context_seconds: float = Field(
        ...,
        ge=0.0,
        description="Time spent loading data, building evidence, and preparing the prompt.",
    )


class SummaryPipelineMetrics(BaseModel):
    """Non-timing pipeline facts (chunk counts, row counts, etc.)."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_case_note_rows: int = Field(..., ge=0, description="Case-note rows loaded for this LAS.")
    llm_context_chunks_used: int = Field(
        ...,
        ge=0,
        description="Structured + raw note chunks counted for the LLM context budget.",
    )
    narrative_evidence_groups: int = Field(
        ...,
        ge=0,
        description="Sentence-aligned evidence groups in the response.",
    )


class GenerateSummaryResponse(BaseModel):
    """Clean response payload for summary generation."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    demographics: PatientDemographics
    living_status: ClientLivingStatus = Field(
        ...,
        description="From structured deceased_flag on loaded rows (unknown if unset).",
    )
    timings: SummaryTimings
    pipeline_metrics: SummaryPipelineMetrics
    summary: SummaryPayload
    evidence: List[NarrativeEvidenceGroup] = Field(
        default_factory=list,
        description="Sentence-level citations; persisted as JSON to Turso clients.narrative_evidence_json when enabled.",
    )


class BatchGenerateSummaryRequest(BaseModel):
    """
    Internal batch parameters for POST /summary/batch (built from ``X-*`` headers only).

    Not accepted as a JSON body on the wire; use ``X-All-Patients``, ``X-Las-Ids``,
    ``X-Max-Patients``.
    """
    model_config = ConfigDict(extra="forbid")

    las_ids: Optional[List[int]] = Field(
        default=None,
        description="LAS IDs to summarize (deduped, order kept when all_patients is false).",
    )
    all_patients: bool = Field(
        default=False,
        description="Include every LAS ID with case notes in the default dataset (union with las_ids).",
    )
    max_patients: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional cap for this request (combined with SUMMARY_BATCH_MAX_PATIENTS when set).",
    )

    @model_validator(mode="after")
    def _at_least_one_source(self) -> BatchGenerateSummaryRequest:
        if not self.all_patients and (self.las_ids is None or len(self.las_ids) == 0):
            raise ValueError("Provide non-empty las_ids or set all_patients to true.")
        return self


class BatchGenerateSummaryItem(BaseModel):
    """One item result for a batch summary call."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    las_id: int
    ok: bool
    result: Optional[GenerateSummaryResponse] = None
    error: Optional[str] = None


class BatchGenerateSummaryResponse(BaseModel):
    """Response payload for generating multiple summaries."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id_resolved: Optional[str] = None
    items: List[BatchGenerateSummaryItem]


class HealthResponse(BaseModel):
    """Basic healthcheck response."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str = "ok"
    service: str = "redcar-long-term-summary"
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.utcnow())
    turso_connection_mode: Optional[str] = None
    turso_database_host: Optional[str] = None