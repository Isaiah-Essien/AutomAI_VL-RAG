"""
CLI entry point for running summary evaluation experiments.

Compares baseline (no windowing) vs windowed configurations.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from app.db.session import session_scope, try_sync
from app.services.dni_catalog import DniCatalog
from app.services.turso_repository import TursoRepository
from app.utils.config import get_settings, load_environment

from evaluation.evaluation_las_ids import resolve_evaluation_las_ids
from evaluation.experiment_config import (
    EvaluationExperimentConfig,
    default_windowing_variants,
)
from evaluation.plots import plot_evaluation_results
from evaluation.summary_evaluation_runner import SummaryEvaluationRunner


def _comma_separated_ints(raw: str | None) -> list[int]:
    """Parse '1,2, 3' into [1, 2, 3]. Empty string -> []."""
    if raw is None or not str(raw).strip():
        return []
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


class EvaluationCli:
    """CLI for running summary evaluation experiments."""

    def build_parser(self) -> argparse.ArgumentParser:
        """Build the command-line parser."""
        parser = argparse.ArgumentParser(
            prog="evaluation",
            description=(
                "Run windowing evals: each LAS ID x each variant, with LLM judge scores. "
                "Give comma-separated IDs, and/or -a for everyone in the imported dataset."
            ),
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Quick examples:
  python -m evaluation 100,200,300
  python -m evaluation -a
  python -m evaluation -a 50
  python -m evaluation -n trial1 10,11

Legacy (still works):  --patient-ids 1,2,3
""".strip(),
        )
        parser.add_argument(
            "ids",
            nargs="?",
            default=None,
            metavar="IDS",
            help="Comma-separated LAS IDs, e.g. 100,200,300 (optional if you use -a).",
        )
        parser.add_argument(
            "-a",
            "--all",
            action="store_true",
            help="Include every LAS ID in the default imported dataset (union with IDS).",
        )
        parser.add_argument(
            "--patient-ids",
            dest="patient_ids_legacy",
            default=None,
            help=argparse.SUPPRESS,
        )
        parser.add_argument(
            "-n",
            "--run-name",
            type=str,
            default="windowing_experiment",
            metavar="NAME",
            help="Prefix for output CSV (default: windowing_experiment).",
        )
        parser.add_argument(
            "-o",
            "--output-dir",
            type=Path,
            default=Path("evaluation/outputs"),
            metavar="DIR",
            help="Where to write CSV and plots (default: evaluation/outputs).",
        )
        parser.add_argument(
            "--no-plot",
            action="store_true",
            help="Skip PNG plots after the run.",
        )
        parser.add_argument(
            "--dotenv-path",
            type=Path,
            default=Path(".env"),
            help=argparse.SUPPRESS,
        )
        return parser

    def run(self) -> None:
        """Execute the evaluation run."""
        parser = self.build_parser()
        args = parser.parse_args()

        load_environment(args.dotenv_path)
        settings = get_settings()

        explicit = sorted(
            set(_comma_separated_ints(args.ids) + _comma_separated_ints(args.patient_ids_legacy)),
        )

        if not args.all and not explicit:
            parser.error("Need LAS IDs (e.g. 100,200) and/or -a. Try: python -m evaluation --help")

        config: EvaluationExperimentConfig

        with session_scope(settings) as session:
            try_sync(settings)
            repo = TursoRepository(session=session)
            try:
                DniCatalog.from_repo(repo)
            except Exception:
                DniCatalog.from_csv(settings.dni_csv_path)

            try:
                las_ids = resolve_evaluation_las_ids(
                    repo=repo,
                    default_dataset_pointer_name=settings.default_dataset_id,
                    include_all_from_dataset=args.all,
                    explicit_las_ids=explicit,
                )
            except RuntimeError as exc:
                raise SystemExit(str(exc)) from exc

            config = EvaluationExperimentConfig(
                run_name=args.run_name,
                las_ids=las_ids,
                variants=default_windowing_variants(),
            )

            runner = SummaryEvaluationRunner(
                base_settings=settings,
                turso_repo=repo,
                output_dir=args.output_dir,
            )
            csv_path = runner.run_experiment(config=config)

        print(f"Wrote evaluation results to {csv_path}")

        if not args.no_plot:
            plots = plot_evaluation_results(csv_path, output_dir=args.output_dir)
            if plots:
                print(f"Generated plots: {[str(p) for p in plots]}")
            else:
                print("Plot generation skipped (install matplotlib for plots).")


if __name__ == "__main__":
    EvaluationCli().run()
