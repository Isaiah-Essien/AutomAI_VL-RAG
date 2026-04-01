from __future__ import annotations

from typing import List, Optional

from app.core.models import EvidenceItem, PatientEvidence
from app.core.summary_data_profile import SummaryDataProfile


class RedcarPromptV1:
    """
    Prompt builder for Redcar long-term summary generation (v1).

    Combines demographics with structured retriever evidence; when windowing includes
    raw DB case notes, those chunks are placed before the structured evidence block.
    """

    VERSION = "redcar_prompt_v1"

    @classmethod
    def build(
        cls,
        evidence: PatientEvidence,
        chunk_texts: Optional[List[str]] = None,
        raw_case_note_chunk_texts: Optional[List[str]] = None,
        data_profile: Optional[SummaryDataProfile] = None,
    ) -> str:
        """
        Build the narrative prompt.

        Args:
            evidence: PatientEvidence produced by the retriever.
            chunk_texts: Optional pre-chunked structured evidence (when windowing).
                When non-empty, used instead of building KEY/CURRENT blocks from evidence.
            raw_case_note_chunk_texts: Optional chunked raw DB case notes (one JSON line
                per row with ``row_id`` for citations). Shown before structured evidence.
            data_profile: Optional prepare-phase profile (note count, gaps, dynamic word band).
                When omitted, uses the legacy 150–220 word band and no DATA COVERAGE block.

        Returns:
            Fully formatted prompt string.
        """
        min_w = data_profile.min_words if data_profile else 150
        max_w = data_profile.max_words if data_profile else 220
        instructions = cls._instructions(min_w, max_w)
        coverage_prefix = ""
        if data_profile:
            coverage_prefix = data_profile.prompt_paragraph + "\n\n"
        demographics_block = cls._build_demographics_block(evidence)

        raw_block = ""
        if raw_case_note_chunk_texts:
            raw_joined = "\n\n---\n\n".join(raw_case_note_chunk_texts)
            raw_block = (
                "RAW CASE NOTES FROM DATABASE (chronological; each line is JSON with row_id for [rN] cites):\n"
                f"{raw_joined}\n\n"
            )

        if chunk_texts:
            evidence_block = "\n\n---\n\n".join(chunk_texts)
        else:
            key_evidence_block = cls._build_evidence_block(
                title="KEY EVIDENCE (DNI + safeguarding + major events)",
                items=evidence.key_evidence,
            )
            current_context_block = cls._build_evidence_block(
                title="CURRENT CONTEXT EVIDENCE",
                items=evidence.current_context,
            )
            evidence_block = f"{key_evidence_block}\n\n{current_context_block}"

        evidence_intro = ""
        if raw_block:
            evidence_intro = (
                "STRUCTURED EVIDENCE (retriever output; cite [rN] consistently with raw notes above):\n"
            )

        return f"""
{coverage_prefix}Create a concise, narrative-style summary ({min_w}-{max_w} words) of a client's journey, designed for UK social workers to quickly understand the client's situation from provided case notes and assessments. Base the summary solely on available data only do not assume or invent details. The summary should read like a compelling story, focusing on the "golden thread" of the client's life and care needs, avoiding analytical or overly detailed breakdowns. Include the following key elements, if available: age, current placement (e.g., home, care home), care arrangements (e.g., carer visits, 24-hour care), past medical and psychiatric history, family involvement, chronic issues, current risks (e.g., falls, self-neglect), clinical description, specific support needs (e.g., dressing, meals), and relevant legal or medical statuses (e.g., DOLS, DNACPR, allergies). Prioritize a human-centered, empathetic tone that highlights the client's circumstances and care context. Use person-centered, strengths-based language (e.g., "living with dementia" instead of "suffering from dementia"), avoiding stigma, and highlight the client's humanity, preferences, and any cultural or identity factors.
Follow this outline: a. Introduction: Start with basic demographics (e.g., age, gender if relevant) and current living situation. b. Journey: Summarise key life events, past medical/psychiatric history, family involvement, and chronic issues. c. Current Context: Describe placement (e.g., home, care home), care arrangements (e.g., carer visits, 24-hour support), risks (e.g., falls, self-neglect), clinical needs, specific support requirements (e.g., assistance with dressing, meals), and legal/medical statuses (e.g., DoLS, DNACPR, allergies, safeguarding concerns). d. Outlook: End with strengths, preferences, and potential next steps if evident.

For example: "Ahmed, a resilient 78-year-old widower from a South Asian background, lives independently at home with daily support from his daughter and community carers. His journey includes managing diabetes and a history of depression following migration, but he draws strength from his faith and gardening hobby. Currently, he faces mobility risks from arthritis, requiring twice-daily visits for medication and meal prep, under a DoLS authorisation. He prefers culturally appropriate meals and values family involvement in decisions."

{instructions}

STRUCTURE:
a. Introduction – age (if available), gender (if available), ethnicity (if available), current living situation (if known).
b. Journey – key life events, medical/psychiatric history, safeguarding involvement, family involvement, chronic issues.
c. Current Context – current placement, care arrangements, risks, support needs, legal/medical statuses.
d. Outlook – strengths, preferences, and next steps if evident.

PATIENT DEMOGRAPHICS:
{demographics_block}

{raw_block}{evidence_intro}{evidence_block}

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
    def _instructions(min_words: int, max_words: int) -> str:
        return f"""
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