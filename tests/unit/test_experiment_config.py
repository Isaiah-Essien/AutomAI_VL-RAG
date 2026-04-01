"""Unit tests for evaluation experiment config."""
from __future__ import annotations

from evaluation.experiment_config import (
    EvaluationExperimentConfig,
    WindowingVariant,
    default_baseline_variant,
    default_windowing_variants,
)


class TestWindowingVariant:
    """Tests for WindowingVariant."""

    def test_baseline_disabled(self) -> None:
        v = default_baseline_variant()
        assert v.name == "baseline_no_windowing"
        assert v.enabled is False

    def test_custom_variant(self) -> None:
        v = WindowingVariant(
            name="custom",
            enabled=True,
            max_chars_per_chunk=12_000,
            overlap_chars=1_000,
            max_llm_chunks=4,
        )
        assert v.enabled is True
        assert v.max_llm_chunks == 4


class TestDefaultWindowingVariants:
    """Tests for default_windowing_variants."""

    def test_includes_baseline(self) -> None:
        variants = default_windowing_variants()
        names = [v.name for v in variants]
        assert "baseline_no_windowing" in names

    def test_includes_windowed(self) -> None:
        variants = default_windowing_variants()
        enabled = [v.enabled for v in variants]
        assert True in enabled
        assert False in enabled


class TestEvaluationExperimentConfig:
    """Tests for EvaluationExperimentConfig."""

    def test_creation(self) -> None:
        config = EvaluationExperimentConfig(
            run_name="test_run",
            las_ids=[100, 200],
            variants=default_windowing_variants(),
        )
        assert config.run_name == "test_run"
        assert config.las_ids == [100, 200]
        assert len(config.variants) >= 2
