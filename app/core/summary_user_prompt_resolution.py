"""
Resolved long-term summary user message (Langfuse-first when configured).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional


@dataclass(frozen=True)
class ResolvedSummaryUserPrompt:
    """
    Final user prompt text plus observability fields.

    ``langfuse_prompt_folder`` / ``langfuse_prompt_title`` split
    ``LANGFUSE_SUMMARY_PROMPT_NAME`` at the first ``/`` (folder / prompt title).

    ``langfuse_managed_prompt`` is the SDK prompt object from ``get_prompt`` when the user
    message was compiled from Langfuse; pass it to generations so prompt analytics update.
    """

    text: str
    prompt_source: str
    origin: Literal["langfuse", "codebase"]
    langfuse_full_identifier: str
    langfuse_prompt_folder: str
    langfuse_prompt_title: str
    langfuse_prompt_label: str
    langfuse_managed_prompt: Optional[Any] = None
