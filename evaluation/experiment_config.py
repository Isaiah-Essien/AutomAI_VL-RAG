"""
Evaluation experiment configuration.

Defines variants for research comparison: baseline (no windowing) vs
windowed configurations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from app.utils.windowing_defaults import WindowingDefaultValues as WD


@dataclass(frozen=True)
class WindowingVariant:
    """
    A single windowing configuration for evaluation.

    Attributes:
        name: Short identifier for the variant.
        enabled: Whether windowing is enabled.
        max_chars_per_chunk: Max chars per chunk when enabled.
        overlap_chars: Overlap between chunks when enabled.
        max_llm_chunks: Max number of chunks when enabled.
        include_raw_case_notes: Include chunked raw DB case notes alongside evidence.
    """

    name: str
    enabled: bool
    max_chars_per_chunk: int = WD.MAX_CHARS_PER_CHUNK
    overlap_chars: int = WD.OVERLAP_CHARS
    max_llm_chunks: int = WD.MAX_LLM_CHUNKS
    include_raw_case_notes: bool = WD.INCLUDE_RAW_CASE_NOTES


@dataclass(frozen=True)
class EvaluationExperimentConfig:
    """
    Configuration for a full evaluation run.

    Attributes:
        run_name: Unique name for this run (used in output filenames).
        las_ids: List of patient LAS IDs to evaluate.
        variants: List of windowing variants to compare.
    """

    run_name: str
    las_ids: List[int]
    variants: List[WindowingVariant] = field(default_factory=list)


def default_baseline_variant() -> WindowingVariant:
    """Baseline: no windowing."""
    return WindowingVariant(
        name="baseline_no_windowing",
        enabled=False,
    )


def default_windowing_variants() -> List[WindowingVariant]:
    """Default windowing variants for research comparison."""
    return [
        default_baseline_variant(),
        WindowingVariant(
            name="windowing_24k_2k_6",
            enabled=True,
            max_chars_per_chunk=WD.MAX_CHARS_PER_CHUNK,
            overlap_chars=WD.OVERLAP_CHARS,
            max_llm_chunks=WD.MAX_LLM_CHUNKS,
        ),
        WindowingVariant(
            name="windowing_12k_1k_8",
            enabled=True,
            max_chars_per_chunk=12_000,
            overlap_chars=1_000,
            max_llm_chunks=8,
        ),
    ]
