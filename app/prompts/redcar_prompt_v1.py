"""
Long-term summary user prompt (v1): one full body string from the codebase.

``USER_PROMPT_BODY`` is the entire user message: all static instructions are written out;
only ``{coverage_prefix}``, word-band numbers, demographics, and evidence blocks are
placeholders. A major-claims taxonomy block (``MajorClaimsCitationGuidance``) defines
which kinds of patient-specific facts need citation spread across sentences. Langfuse uses
the Mustache copy from ``langfuse_summary_user_prompt_text()``.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from app.core.major_claim_taxonomy import MajorClaimsCitationGuidance
from app.core.models import EvidenceItem, PatientEvidence
from app.core.summary_data_profile import SummaryDataProfile

# --- Full static prose (same wording as historical v1; word band uses placeholders) ---

_INTRO_AND_STYLE = """Create a concise, narrative-style summary ({min_words}-{max_words} words) of a client's journey, designed for social care practitioners across African contexts to quickly understand the client's situation from provided case notes and assessments. Base the summary solely on available data only do not assume or invent details. The summary should read like a compelling story, focusing on the "golden thread" of the client's life and care needs, avoiding analytical or overly detailed breakdowns. Include the following key elements, if available: age, current placement (e.g., home, residential care), care arrangements (e.g., carer visits, 24-hour care), past medical and psychiatric history, family involvement, chronic issues, current risks (e.g., falls, self-neglect), clinical description, specific support needs (e.g., dressing, meals), and relevant legal or medical statuses (e.g., advance care planning, mental health holds, allergies) as stated in the notes. Prioritize a human-centered, empathetic tone that highlights the client's circumstances and care context. Use person-centered, strengths-based language (e.g., "living with dementia" instead of "suffering from dementia"), avoiding stigma, and highlight the client's humanity, preferences, and any cultural or identity factors.
Follow this outline: a. Introduction: Start with basic demographics (e.g., age, gender if relevant) and current living situation. b. Journey: Summarise key life events, past medical/psychiatric history, family involvement, and chronic issues. c. Current Context: Describe placement (e.g., home, residential care), care arrangements (e.g., carer visits, 24-hour support), risks (e.g., falls, self-neglect), clinical needs, specific support requirements (e.g., assistance with dressing, meals), and legal/medical statuses (e.g., capacity or safeguarding measures, advance care wishes, allergies). d. Outlook: End with strengths, preferences, and potential next steps if evident.

For example: "Amara, a 72-year-old woman, lives at home with her son with support from daily community health visits for medication and mobility. Her notes describe hypertension and arthritis alongside active involvement in faith and extended family gatherings. She faces falls risk when moving around the compound; the record mentions a referral for safer flooring and handrails. She prefers shared family meals and to be consulted before any change in her care plan."
"""

_CITATION_INSTRUCTIONS = """
You must:
- Use ONLY the evidence provided below.
- Do NOT assume or invent any information.
- If a requested element is not present in the evidence, omit it.
- Incorporate any detected Do Not Ignore (DNI) events if present.
- If evidence indicates the person is deceased (e.g., Death DNI event or deceased flag), explicitly state this once, use past-tense wording where appropriate, and do not imply ongoing or future care.
- If structured flags indicate disability or living alone, mention them as current context where relevant and avoid contradictory wording.
- If guide-term evidence appears (tags like outcomes/interventions/risks/trends/patterns), use it as grounding context and keep claims citation-backed.
- Write between {min_words} and {max_words} words.
- Use person-centred, strengths-based language (e.g., "living with dementia" not "suffering from dementia").
- Avoid stigma and avoid analytical or overly detailed breakdowns.
- Cite supporting row_ids inline in square brackets, e.g., [r123], [r45].
- Every major claim must be supported by at least one citation; if unsure, omit the claim.
- Do not fabricate age; only mention age if it exists in the evidence.
""".strip()

_MAJOR_CLAIMS_BLOCK = MajorClaimsCitationGuidance.prompt_section()

_STRUCTURE_OUTLINE_BLOCK = """STRUCTURE:
a. Introduction – age (if available), gender (if available), ethnicity (if available), current living situation (if known).
b. Journey – key life events, medical/psychiatric history, safeguarding involvement, family involvement, chronic issues.
c. Current Context – current placement, care arrangements, risks, support needs, legal/medical statuses.
d. Outlook – strengths, preferences, and next steps if evident."""

_CLOSING_INSTRUCTION = "Now generate the final narrative summary."

# Entire user message: static text is explicit; only the listed fields are substituted per request.
USER_PROMPT_BODY = (
    "{coverage_prefix}"
    + _INTRO_AND_STYLE
    + "\n\n"
    + _CITATION_INSTRUCTIONS
    + "\n\n"
    + _MAJOR_CLAIMS_BLOCK
    + "\n\n"
    + _STRUCTURE_OUTLINE_BLOCK
    + "\n\nPATIENT DEMOGRAPHICS:\n{demographics_block}\n\n{raw_case_notes_block}{evidence_intro_line}{structured_evidence_block}\n\n"
    + _CLOSING_INSTRUCTION
)

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def langfuse_summary_user_prompt_text() -> str:
    """
    Full Langfuse text prompt: same prose as ``USER_PROMPT_BODY``, with ``{{name}}`` for
    Mustache compile (matches what you paste in the Langfuse UI).
    """
    return _PLACEHOLDER_RE.sub(r"{{\1}}", USER_PROMPT_BODY)


class RedcarPromptV1:
    """
    Prompt builder for Redcar long-term summary generation (v1).

    Langfuse (primary) and local fallback both use ``USER_PROMPT_BODY`` + ``build_variable_map``.
    """

    VERSION = "redcar_prompt_v1_major_claims"

    @classmethod
    def build(
        cls,
        evidence: PatientEvidence,
        chunk_texts: Optional[List[str]] = None,
        raw_case_note_chunk_texts: Optional[List[str]] = None,
        data_profile: Optional[SummaryDataProfile] = None,
    ) -> str:
        """Build the narrative prompt (same string Langfuse produces after compile)."""
        return cls.render_user_message(
            cls.build_variable_map(evidence, chunk_texts, raw_case_note_chunk_texts, data_profile)
        )

    @classmethod
    def build_variable_map(
        cls,
        evidence: PatientEvidence,
        chunk_texts: Optional[List[str]] = None,
        raw_case_note_chunk_texts: Optional[List[str]] = None,
        data_profile: Optional[SummaryDataProfile] = None,
    ) -> Dict[str, str]:
        """
        Variables for ``USER_PROMPT_BODY.format`` / Langfuse ``compile``.

        Keys: coverage_prefix, min_words, max_words, demographics_block, raw_case_notes_block,
        evidence_intro_line, structured_evidence_block.
        """
        min_w = data_profile.min_words if data_profile else 150
        max_w = data_profile.max_words if data_profile else 220
        coverage_prefix = ""
        if data_profile:
            coverage_prefix = data_profile.prompt_paragraph + "\n\n"
        demographics_block = cls._build_demographics_block(evidence)

        raw_case_notes_block = ""
        if raw_case_note_chunk_texts:
            raw_joined = "\n\n---\n\n".join(raw_case_note_chunk_texts)
            raw_case_notes_block = (
                "RAW CASE NOTES FROM DATABASE (chronological; each line is JSON with row_id for [rN] cites):\n"
                f"{raw_joined}\n\n"
            )

        if chunk_texts:
            structured_evidence_block = "\n\n---\n\n".join(chunk_texts)
        else:
            key_evidence_block = cls._build_evidence_block(
                title="KEY EVIDENCE (DNI + safeguarding + major events)",
                items=evidence.key_evidence,
            )
            current_context_block = cls._build_evidence_block(
                title="CURRENT CONTEXT EVIDENCE",
                items=evidence.current_context,
            )
            structured_evidence_block = f"{key_evidence_block}\n\n{current_context_block}"

        evidence_intro_line = ""
        if raw_case_notes_block:
            evidence_intro_line = (
                "STRUCTURED EVIDENCE (retriever output; cite [rN] consistently with raw notes above):\n"
            )

        return {
            "coverage_prefix": coverage_prefix,
            "min_words": str(min_w),
            "max_words": str(max_w),
            "demographics_block": demographics_block,
            "raw_case_notes_block": raw_case_notes_block,
            "evidence_intro_line": evidence_intro_line,
            "structured_evidence_block": structured_evidence_block,
        }

    @staticmethod
    def render_user_message(variables: Dict[str, str]) -> str:
        """Local fallback after Langfuse: identical final string when variables match."""
        return USER_PROMPT_BODY.format(**variables).strip()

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
