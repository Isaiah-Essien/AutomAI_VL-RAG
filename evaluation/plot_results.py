"""
CLI: regenerate figures from an existing evaluation CSV.

Usage:
    python -m evaluation.plot_results evaluation/outputs/windowing_experiment_20250101_120000.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.plots import plot_evaluation_results


class PlotResultsCli:
    """Command-line entry for plotting saved evaluation runs."""

    def build_parser(self) -> argparse.ArgumentParser:
        """Build argument parser."""
        parser = argparse.ArgumentParser(
            description="Generate latency and quality metric plots from evaluation CSV.",
        )
        parser.add_argument(
            "csv_path",
            type=Path,
            help="Path to evaluation CSV (e.g. evaluation/outputs/run_20250101_120000.csv).",
        )
        parser.add_argument(
            "--output-dir",
            type=Path,
            default=None,
            help="Directory for PNG files (default: same folder as CSV).",
        )
        return parser

    def run(self) -> None:
        """Load CSV and write all plots."""
        args = self.build_parser().parse_args()
        if not args.csv_path.is_file():
            raise SystemExit(f"File not found: {args.csv_path}")

        paths = plot_evaluation_results(args.csv_path, output_dir=args.output_dir)
        if not paths:
            print("No plots generated (install matplotlib or no plottable rows).")
        else:
            print(f"Wrote {len(paths)} figure(s):")
            for p in paths:
                print(f"  {p}")


if __name__ == "__main__":
    PlotResultsCli().run()
