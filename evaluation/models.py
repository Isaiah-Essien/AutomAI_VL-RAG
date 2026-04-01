from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class EvaluationBatchConfig:
    """Configuration for a single evaluation batch."""

    name: str
    model: str
    temperature: float
    max_output_tokens: int
    request_timeout_seconds: float
    retriever_max_rows_per_dni_event: int
    retriever_snippet_char_limit: int
    retriever_recent_context_rows: int
    evaluation_model: Optional[str] = None
    evaluation_temperature: float = 0.0
    evaluation_max_output_tokens: int = 300
    evaluation_timeout_seconds: float = 60.0

    def as_batch_label(self) -> str:
        """Return a compact batch label suitable for CSV output."""
        return (
            f"name={self.name}; "
            f"model={self.model}; "
            f"temperature={self.temperature}; "
            f"max_output_tokens={self.max_output_tokens}; "
            f"request_timeout_seconds={self.request_timeout_seconds}; "
            f"retriever_max_rows_per_dni_event={self.retriever_max_rows_per_dni_event}; "
            f"retriever_snippet_char_limit={self.retriever_snippet_char_limit}; "
            f"retriever_recent_context_rows={self.retriever_recent_context_rows}"
        )


@dataclass(frozen=True)
class SummaryGenerationResult:
    """Represents the result of one completed evaluation batch."""

    batch: EvaluationBatchConfig
    patient_id: int
    output: str
    evaluation_summary: str
    generation_model_used: str
    evaluation_model_used: str