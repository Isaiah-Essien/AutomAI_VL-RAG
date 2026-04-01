"""Allow ``python -m evaluation`` as a shortcut for ``python -m evaluation.run_evaluation``."""
from __future__ import annotations

from evaluation.run_evaluation import EvaluationCli

if __name__ == "__main__":
    EvaluationCli().run()
