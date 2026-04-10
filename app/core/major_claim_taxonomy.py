"""
Major claim categories for long-term narrative summaries (social care, African contexts).

Used to operationalise citation expectations in ``redcar_prompt_v1``: each category
names a class of patient-specific factual assertions that should be citation-backed
when stated, and citations should be spread across sentences where possible.
"""

from __future__ import annotations

from enum import StrEnum
from typing import ClassVar, Final, Tuple


class MajorClaimCategory(StrEnum):
    """
    Claim families that typically require row-backed citations when asserted.

    Values are stable identifiers (logging, tests); human labels live in
    ``MajorClaimsCitationGuidance``.
    """

    PLACEMENT_AND_LIVING = "placement_and_living"
    HEALTH_AND_FUNCTION = "health_and_function"
    FORMAL_CARE_AND_SERVICES = "formal_care_and_services"
    EQUIPMENT_AND_ADAPTATIONS = "equipment_and_adaptations"
    RISKS_AND_SAFEGUARDING = "risks_and_safeguarding"
    LEGAL_AND_FUNDING = "legal_and_funding"
    FAMILY_AND_INFORMAL_CARE = "family_and_informal_care"
    TRAJECTORY_AND_TRANSITIONS = "trajectory_and_transitions"
    CURRENT_PLAN_AND_OUTLOOK = "current_plan_and_outlook"


class MajorClaimsCitationGuidance:
    """
    Produces the static prompt subsection that defines major claims and citation spread.

    Wording is domain-specific (Redcar long-term summary) and intentionally duplicated
    in tests via substring checks only where stable.
    """

    _ROWS: ClassVar[Tuple[Tuple[MajorClaimCategory, str, str], ...]] = (
        (
            MajorClaimCategory.PLACEMENT_AND_LIVING,
            "Placement & living situation",
            "where the person lives, with whom, care home name, housing tenure or landlord when stated.",
        ),
        (
            MajorClaimCategory.HEALTH_AND_FUNCTION,
            "Health & functional status",
            "diagnoses, mobility, cognition, continence, mental health, nutrition when stated.",
        ),
        (
            MajorClaimCategory.FORMAL_CARE_AND_SERVICES,
            "Formal care & services",
            "care package, provider, visit frequency, home or facility visits, community nursing, day programmes, insurance or public-sector care routes when stated.",
        ),
        (
            MajorClaimCategory.EQUIPMENT_AND_ADAPTATIONS,
            "Equipment & adaptations",
            "OT outcomes, major aids (hoist, grab rails, assistive call devices) when stated.",
        ),
        (
            MajorClaimCategory.RISKS_AND_SAFEGUARDING,
            "Risks & safeguarding",
            "falls, self-neglect, abuse or exploitation concerns, substance use, significant incidents.",
        ),
        (
            MajorClaimCategory.LEGAL_AND_FUNDING,
            "Legal & funding frameworks",
            "mental capacity or detention frameworks, mental health community treatment, guardianship, power of attorney, advance care refusals, funding split when stated.",
        ),
        (
            MajorClaimCategory.FAMILY_AND_INFORMAL_CARE,
            "Family & informal care",
            "primary carer, carer strain, next of kin, advocacy when stated.",
        ),
        (
            MajorClaimCategory.TRAJECTORY_AND_TRANSITIONS,
            "Trajectory & transitions",
            "hospital admissions, discharge pathways, moves between settings, death when stated.",
        ),
        (
            MajorClaimCategory.CURRENT_PLAN_AND_OUTLOOK,
            "Current plan & outlook",
            "reviews, next steps, case closure, pending assessments when stated.",
        ),
    )

    _HEADER: Final[str] = """MAJOR CLAIMS AND CITATIONS:
A "major claim" is any patient-specific factual statement a reader would expect to trace to the case notes—not generic tone, not empty reassurance, not meta-commentary about record gaps unless the notes explicitly say so.

Citation discipline:
- Put inline [rN] citations in the same sentence as the fact they support.
- Spread citations across several sentences when you cover multiple areas below; avoid bunching every row_id into one sentence unless a single sentence is the only place you state facts.
- If the evidence supports several of the areas below, aim for distinct cited sentences for different areas (Introduction / Journey / Current / Outlook), not one block of cites at the end.
- If a category has no support in the evidence, omit that category—do not invent facts to satisfy coverage.

When you assert facts, align citations with these areas (omit any with no evidence):"""

    @classmethod
    def prompt_section(cls) -> str:
        """Return a single block suitable for insertion into the user prompt (plain text, no placeholders)."""
        lines = [cls._HEADER.strip()]
        for idx, (_cat, title, hint) in enumerate(cls._ROWS, start=1):
            lines.append(f"{idx}. **{title}** — {hint}")
        return "\n".join(lines).strip()

    @classmethod
    def category_count(cls) -> int:
        """Number of major-claim categories (for tests and metrics)."""
        return len(cls._ROWS)

    @classmethod
    def ordered_categories(cls) -> Tuple[MajorClaimCategory, ...]:
        """Stable ordering of categories as used in the prompt."""
        return tuple(r[0] for r in cls._ROWS)
