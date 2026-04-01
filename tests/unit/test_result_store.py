"""Unit tests for evaluation result store."""
from __future__ import annotations

import tempfile
from pathlib import Path

from evaluation.result_store import (
    EvaluationResultStore,
    EvaluationRunRecord,
)


class TestEvaluationRunRecord:
    """Tests for EvaluationRunRecord."""

    def test_to_csv_row(self) -> None:
        rec = EvaluationRunRecord(
            run_id="abc123",
            run_timestamp="2024-01-15T12:00:00",
            las_id=100,
            variant_name="baseline",
            windowing_enabled=False,
            narrative="Test narrative.",
            model_used="gpt-4",
            total_seconds=5.5,
            llm_seconds=4.2,
            context_seconds=1.3,
            source_rows=10,
            evidence_groups=3,
            chunks_used=1,
            output_chars=450,
            chars_per_second=107.14,
            error=None,
        )
        row = rec.to_csv_row()
        assert row["run_id"] == "abc123"
        assert row["las_id"] == 100
        assert row["variant_name"] == "baseline"
        assert row["windowing_enabled"] is False
        assert row["total_seconds"] == 5.5
        assert row["chunks_used"] == 1


class TestEvaluationResultStore:
    """Tests for EvaluationResultStore."""

    def test_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = EvaluationResultStore(Path(tmp))
            records = [
                EvaluationRunRecord(
                    run_id="r1",
                    run_timestamp="2024-01-15T12:00:00",
                    las_id=100,
                    variant_name="baseline",
                    windowing_enabled=False,
                    narrative="Narrative one.",
                    model_used="gpt-4",
                    total_seconds=5.0,
                    llm_seconds=4.0,
                    context_seconds=1.0,
                    source_rows=5,
                    evidence_groups=2,
                    chunks_used=1,
                    output_chars=400,
                    chars_per_second=100.0,
                    error=None,
                    score_readability=7,
                    score_understandability=8,
                    score_factual_credibility=6,
                    score_citation_quality=7,
                    quality_rationale="Good flow.",
                    quality_judge_model="gpt-4o-mini",
                    quality_judge_response='{"readability":7}',
                    quality_error=None,
                ),
            ]
            csv_path = store.save_run("test_run", records, metadata={"note": "test"})
            assert csv_path.exists()
            loaded = store.load_records(csv_path)
            assert len(loaded) == 1
            assert loaded[0].las_id == 100
            assert loaded[0].narrative == "Narrative one."
            assert loaded[0].chunks_used == 1
            assert loaded[0].score_readability == 7
            assert loaded[0].quality_judge_model == "gpt-4o-mini"
            assert loaded[0].quality_judge_response == '{"readability":7}'
