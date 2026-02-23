from __future__ import annotations

from typing import List

from app.core.models import EvidenceItem, PatientEvidence


class RedcarPromptV1:
    """
    Prompt builder for Redcar long-term summary generation (v1).

    Accepts only citation-backed evidence and demographics (no raw notes).
    """

    VERSION = "redcar_prompt_v1"

    @classmethod
    def build(cls, evidence: PatientEvidence) -> str:
        """
        Build the narrative prompt.

        Args:
            evidence: PatientEvidence produced by the retriever.

        Returns:
            Fully formatted prompt string.
        """
        instructions = cls._instructions()
        demographics_block = cls._build_demographics_block(evidence)
        key_evidence_block = cls._build_evidence_block(
            title="KEY EVIDENCE (DNI + safeguarding + major events)",
            items=evidence.key_evidence,
        )
        current_context_block = cls._build_evidence_block(
            title="CURRENT CONTEXT EVIDENCE",
            items=evidence.current_context,
        )

        return f"""
You are generating a concise, narrative-style summary for UK social workers.

{instructions}

STRUCTURE:
a. Introduction – age (if available), gender (if available), ethnicity (if available), current living situation (if known).
b. Journey – key life events, medical/psychiatric history, safeguarding involvement, family involvement, chronic issues.
c. Current Context – current placement, care arrangements, risks, support needs, legal/medical statuses.
d. Outlook – strengths, preferences, and next steps if evident.

PATIENT DEMOGRAPHICS:
{demographics_block}

{key_evidence_block}

{current_context_block}

Now generate the final narrative summary.
""".strip()

    @staticmethod
    def _build_demographics_block(evidence: PatientEvidence) -> str:
        d = evidence.demographics
        return "\n".join(
            [
                f"LAS ID: {d.las_id}",
                f"Gender: {d.gender.value if d.gender else 'Not available'}",
                f"Ethnicity: {d.ethnicity or 'Not available'}",
                f"Religion: {d.religion or 'Not available'}",
                f"LSOA Code: {d.lsoa_code or 'Not available'}",
                f"Housing Provider: {d.housing_provider or 'Not available'}",
            ]
        )

    @staticmethod
    def _build_evidence_block(title: str, items: List[EvidenceItem]) -> str:
        if not items:
            return f"{title}:\nNo evidence available."

        lines = [f"{title}:"]
        for item in items:
            citation_str = ", ".join(f"r{c.row_id}" for c in item.citations)
            if item.dni_event_type:
                lines.append(
                    f"- DNI Event: {item.dni_event_type} | Evidence: {item.text_snippet} [{citation_str}]"
                )
            else:
                lines.append(f"- {item.category.value}: {item.text_snippet} [{citation_str}]")
        return "\n".join(lines)

    @staticmethod
    def _instructions() -> str:
        return """
You must:
- Use ONLY the evidence provided below.
- Do NOT assume or invent any information.
- If a requested element is not present in the evidence, omit it.
- Incorporate any detected Do Not Ignore (DNI) events if present.
- Write between 150 and 220 words.
- Use person-centred, strengths-based language (e.g., "living with dementia" not "suffering from dementia").
- Avoid stigma and avoid analytical or overly detailed breakdowns.
- Cite supporting row_ids inline in square brackets, e.g., [r123], [r45].
- Every major claim must be supported by at least one citation; if unsure, omit the claim.
- Do not fabricate age; only mention age if it exists in the evidence.
""".strip()