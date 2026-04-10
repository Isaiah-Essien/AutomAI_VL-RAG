from __future__ import annotations

from dataclasses import dataclass

from app.core.models import PatientEvidence
from app.prompts.redcar_prompt_v1 import RedcarPromptV1

from evaluation.models import EvaluationBatchConfig


@dataclass(frozen=True)
class EvaluationPromptBuilder:
    """Build generation and evaluation prompts for batch experiments."""

    def build_generation_prompt(
        self,
        *,
        evidence: PatientEvidence,
        batch: EvaluationBatchConfig,
    ) -> str:
        """Build the generation prompt for a single evaluation batch."""
        base_prompt = RedcarPromptV1.build(evidence)
        return (
            f"{base_prompt.strip()}\n\n"
            "BATCH PARAMETERS\n"
            f"{batch.as_batch_label()}\n\n"
            "Return one citation-backed summary only. Preserve inline row citations such as [r12]. "
            "Do not omit citations."
        )

    def build_evaluation_prompt(
        self,
        *,
        patient_id: int,
        batch: EvaluationBatchConfig,
        generated_summary: str,
    ) -> str:
        """Build the second-pass prompt used to evaluate a generated summary."""
        return f"""
You are reviewing one generated Redcar patient summary.

Patient ID: {patient_id}
Batch parameters: {batch.as_batch_label()}

Generated summary:
{generated_summary}

Write one concise evaluation summary in plain English.
You must explicitly comment on how the parameter choices appear to be affecting the output quality, style, stability, specificity, and citation behaviour.
Assess factual grounding signals, clarity, coherence, person-centred tone, likely usefulness for social care practitioners in African contexts, citation discipline, and any obvious risks or weaknesses.
Do not use bullet points.
Do not restate the entire summary.
Keep the evaluation to 90-140 words.
""".strip()