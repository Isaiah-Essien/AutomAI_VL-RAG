"""
Evaluation result storage for research reproducibility.

Saves and loads evaluation runs to CSV for analysis and plotting.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class EvaluationRunRecord:
    """
    A single evaluation result (one las_id × one variant).

    Attributes:
        run_id: Unique run identifier.
        run_timestamp: ISO timestamp when the run was executed.
        las_id: Patient LAS ID.
        variant_name: Name of the windowing variant.
        windowing_enabled: Whether windowing was used.
        narrative: Generated narrative text.
        model_used: LLM model identifier.
        total_seconds: End-to-end latency.
        llm_seconds: LLM API latency.
        context_seconds: Context build latency.
        source_rows: Number of case note rows.
        evidence_groups: Number of evidence groups in output.
        chunks_used: Number of context chunks (1 when no windowing).
        output_chars: Character count of raw output.
        chars_per_second: Output throughput.
        error: Error message if run failed.
        Standard quality scores (1–10): set when judge runs successfully.
        quality_judge_response: Raw judge output (JSON text) when scoring succeeds.
    """

    run_id: str
    run_timestamp: str
    las_id: int
    variant_name: str
    windowing_enabled: bool
    narrative: str
    model_used: str
    total_seconds: float
    llm_seconds: float
    context_seconds: float
    source_rows: int
    evidence_groups: int
    chunks_used: int
    output_chars: int
    chars_per_second: Optional[float]
    error: Optional[str] = None
    score_readability: Optional[int] = None
    score_understandability: Optional[int] = None
    score_factual_credibility: Optional[int] = None
    score_citation_quality: Optional[int] = None
    quality_rationale: Optional[str] = None
    quality_judge_model: Optional[str] = None
    quality_judge_response: Optional[str] = None
    quality_error: Optional[str] = None

    def to_csv_row(self) -> Dict[str, Any]:
        """Convert to a flat dict for CSV writing (full narrative and judge text for analysis)."""
        return {
            "run_id": self.run_id,
            "run_timestamp": self.run_timestamp,
            "las_id": self.las_id,
            "variant_name": self.variant_name,
            "windowing_enabled": self.windowing_enabled,
            "narrative": self.narrative,
            "model_used": self.model_used,
            "total_seconds": round(self.total_seconds, 4),
            "llm_seconds": round(self.llm_seconds, 4),
            "context_seconds": round(self.context_seconds, 4),
            "source_rows": self.source_rows,
            "evidence_groups": self.evidence_groups,
            "chunks_used": self.chunks_used,
            "output_chars": self.output_chars,
            "chars_per_second": round(self.chars_per_second, 2) if self.chars_per_second else "",
            "error": self.error or "",
            "score_readability": self.score_readability if self.score_readability is not None else "",
            "score_understandability": self.score_understandability if self.score_understandability is not None else "",
            "score_factual_credibility": self.score_factual_credibility if self.score_factual_credibility is not None else "",
            "score_citation_quality": self.score_citation_quality if self.score_citation_quality is not None else "",
            "quality_rationale": self.quality_rationale or "",
            "quality_judge_model": self.quality_judge_model or "",
            "quality_judge_response": self.quality_judge_response or "",
            "quality_error": self.quality_error or "",
        }


class EvaluationResultStore:
    """
    Persists evaluation results to CSV and JSON.

    Output directory structure:
        output_dir/
            {run_name}_{timestamp}.csv
            {run_name}_{timestamp}_manifest.json
    """

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = Path(output_dir)

    def save_run(
        self,
        run_name: str,
        records: List[EvaluationRunRecord],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save evaluation records to CSV and manifest.

        Returns:
            Path to the saved CSV file.
        """
        self._output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"{run_name}_{timestamp}"

        csv_path = self._output_dir / f"{base_name}.csv"
        manifest_path = self._output_dir / f"{base_name}_manifest.json"

        fieldnames = [
            "run_id", "run_timestamp", "las_id", "variant_name", "windowing_enabled",
            "narrative", "model_used", "total_seconds", "llm_seconds", "context_seconds",
            "source_rows", "evidence_groups", "chunks_used", "output_chars",
            "chars_per_second", "error",
            "score_readability", "score_understandability", "score_factual_credibility",
            "score_citation_quality",
            "quality_rationale",
            "quality_judge_model",
            "quality_judge_response",
            "quality_error",
        ]

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for rec in records:
                writer.writerow(rec.to_csv_row())

        manifest = {
            "run_name": run_name,
            "timestamp": timestamp,
            "record_count": len(records),
            "metadata": metadata or {},
        }
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return csv_path

    def load_records(self, csv_path: Path) -> List[EvaluationRunRecord]:
        """Load evaluation records from a CSV file."""
        records: List[EvaluationRunRecord] = []
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                def _opt_int(key: str) -> Optional[int]:
                    v = row.get(key)
                    if v is None or str(v).strip() == "":
                        return None
                    try:
                        return int(v)
                    except ValueError:
                        return None

                records.append(
                    EvaluationRunRecord(
                        run_id=row.get("run_id", ""),
                        run_timestamp=row.get("run_timestamp", ""),
                        las_id=int(row.get("las_id", 0)),
                        variant_name=row.get("variant_name", ""),
                        windowing_enabled=row.get("windowing_enabled", "").lower() == "true",
                        narrative=row.get("narrative", ""),
                        model_used=row.get("model_used", ""),
                        total_seconds=float(row.get("total_seconds", 0)),
                        llm_seconds=float(row.get("llm_seconds", 0)),
                        context_seconds=float(row.get("context_seconds", 0)),
                        source_rows=int(row.get("source_rows", 0)),
                        evidence_groups=int(row.get("evidence_groups", 0)),
                        chunks_used=int(row.get("chunks_used", 1)),
                        output_chars=int(row.get("output_chars", 0)),
                        chars_per_second=(
                            float(row["chars_per_second"])
                            if row.get("chars_per_second") and str(row.get("chars_per_second")).strip()
                            else None
                        ),
                        error=row.get("error") or None,
                        score_readability=_opt_int("score_readability"),
                        score_understandability=_opt_int("score_understandability"),
                        score_factual_credibility=_opt_int("score_factual_credibility"),
                        score_citation_quality=_opt_int("score_citation_quality"),
                        quality_rationale=row.get("quality_rationale") or None,
                        quality_judge_model=row.get("quality_judge_model") or None,
                        quality_judge_response=row.get("quality_judge_response") or None,
                        quality_error=row.get("quality_error") or None,
                    )
                )
        return records
