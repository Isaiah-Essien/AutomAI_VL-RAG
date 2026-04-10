"""
Print the canonical long-term summary user prompt (Mustache placeholders) for Langfuse.

Run from repo root::

    python scripts/print_langfuse_summary_user_prompt.py

Output matches ``app/prompts/reference/langfuse_summary_user_prompt.txt`` and
``app.prompts.redcar_prompt_v1.langfuse_summary_user_prompt_text()``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.prompts.redcar_prompt_v1 import langfuse_summary_user_prompt_text  # noqa: E402


def main() -> None:
    """Write the Langfuse user prompt body to stdout."""
    print(langfuse_summary_user_prompt_text(), end="")


if __name__ == "__main__":
    main()
