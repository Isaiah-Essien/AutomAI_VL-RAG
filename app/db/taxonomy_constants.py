"""
Canonical Turso table names for care-summary taxonomy CSVs.

Names are SQL-safe snake_case forms of the on-disk filenames (see comments).
Use only these identifiers in dynamic SQL after validation against ``VALID_TAXONOMY_TABLES``.
"""
from __future__ import annotations

from typing import FrozenSet

# CSV: "Do not ignore events instructions - Always Include  In Summary - DNI (1).csv"
TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY = (
    "do_not_ignore_events_always_include_in_summary"
)

# CSV: "Care Summary Guide Terms - {Outcomes|Interventions|Risks|Trends|Patterns}.csv"
TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES = "care_summary_guide_terms_outcomes"
TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS = "care_summary_guide_terms_interventions"
TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS = "care_summary_guide_terms_risks"
TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS = "care_summary_guide_terms_trends"
TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS = "care_summary_guide_terms_patterns"

VALID_TAXONOMY_TABLES: FrozenSet[str] = frozenset(
    {
        TABLE_DO_NOT_IGNORE_EVENTS_ALWAYS_INCLUDE_IN_SUMMARY,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_OUTCOMES,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_INTERVENTIONS,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_RISKS,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_TRENDS,
        TABLE_CARE_SUMMARY_GUIDE_TERMS_PATTERNS,
    }
)

LEGACY_DNI_TABLE = "dni_events"
