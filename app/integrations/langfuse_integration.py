"""
Langfuse: optional remote prompts and generation observability (tokens, model).

Disabled when ``Settings.langfuse`` is ``None`` or ``langfuse`` is not installed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from app.utils.config import LangfuseSettings

logger = logging.getLogger(__name__)


def parse_langfuse_prompt_identifier(full_name: str) -> tuple[str, str]:
    """
    Split a Langfuse prompt path into (folder, prompt_title).

    ``LANGFUSE_SUMMARY_PROMPT_NAME`` uses ``folder/prompt_title`` (first ``/`` only):
    e.g. ``redcar_dev_prompts/redcar-longterm-summary-v1`` →
    (``redcar_dev_prompts``, ``redcar-longterm-summary-v1``). If there is no ``/``,
    folder is empty and the whole string is the prompt title.
    """
    name = (full_name or "").strip()
    if not name:
        return "", ""
    head, sep, tail = name.partition("/")
    if not sep:
        return "", head
    return head, tail


def _try_import_langfuse() -> Any:
    try:
        from langfuse import Langfuse  # type: ignore[import-not-found]

        return Langfuse
    except ImportError:
        return None


class LangfusePromptClient:
    """
    Fetches versioned text prompts from Langfuse and compiles template variables.

    ``summary_prompt_name`` is the Langfuse prompt id (may include a path prefix, e.g.
    ``redcar_dev_prompts/redcar-longterm-summary-v1``). The prompt body must match
    ``app.prompts.redcar_prompt_v1.langfuse_summary_user_prompt_text()``
    (see ``app/prompts/reference/langfuse_summary_user_prompt.txt``).

    On failure, ``compile_summary_user_prompt`` returns ``(None, None)``.
    """

    def __init__(self, settings: LangfuseSettings) -> None:
        Langfuse = _try_import_langfuse()
        if Langfuse is None:
            raise RuntimeError("Install langfuse (see requirements.txt).")
        self._client = Langfuse(
            secret_key=settings.secret_key,
            public_key=settings.public_key,
            host=settings.host,
        )
        self._prompt_name = settings.summary_prompt_name
        self._prompt_label = settings.summary_prompt_label

    def compile_summary_user_prompt(
        self, variables: Dict[str, str]
    ) -> Tuple[Optional[str], Optional[Any]]:
        """
        Pull the configured text prompt from Langfuse and substitute variables.

        Returns ``(compiled_text, prompt_client)``. The ``prompt_client`` object must be
        passed to Langfuse generations so prompt-level analytics (observations, usage)
        are attributed in the UI.

        Variable keys must match placeholders in the Langfuse UI (see
        ``app/prompts/reference/langfuse_summary_user_prompt.txt``).
        """
        try:
            prompt = self._client.get_prompt(self._prompt_name, label=self._prompt_label)
            compiled = prompt.compile(**variables)
            if isinstance(compiled, str):
                return compiled.strip(), prompt
            if isinstance(compiled, list):
                # Chat prompt path (not used for summary v1)
                logger.warning(
                    "Langfuse prompt %s resolved to chat messages; use a text prompt or local fallback.",
                    self._prompt_name,
                )
                return None, None
            return str(compiled).strip(), prompt
        except Exception as exc:
            logger.warning(
                "Langfuse prompt compile failed (name=%s label=%s): %s",
                self._prompt_name,
                self._prompt_label,
                exc,
            )
            return None, None


class LangfuseGenerationObserver:
    """
    Records OpenAI-compatible chat completions as Langfuse generations (tokens, model).

    Uses the current Langfuse Python SDK (``start_observation`` … ``end()``), not the
    removed ``client.trace().generation()`` API. Pass ``langfuse_managed_prompt`` from
    ``get_prompt`` so the UI links generations to managed prompts and updates usage.
    """

    def __init__(self, settings: LangfuseSettings) -> None:
        Langfuse = _try_import_langfuse()
        if Langfuse is None:
            raise RuntimeError("Install langfuse (see requirements.txt).")
        self._client = Langfuse(
            secret_key=settings.secret_key,
            public_key=settings.public_key,
            host=settings.host,
        )

    def record_completion(
        self,
        *,
        trace_name: str,
        model: str,
        messages: List[Dict[str, str]],
        output_text: str,
        usage_prompt_tokens: Optional[int],
        usage_completion_tokens: Optional[int],
        metadata: Optional[Dict[str, Any]] = None,
        model_parameters: Optional[Dict[str, Any]] = None,
        langfuse_managed_prompt: Optional[Any] = None,
    ) -> None:
        """Emit one generation observation; swallow errors so LLM paths never fail."""
        try:
            ud: Optional[Dict[str, int]] = None
            if usage_prompt_tokens is not None or usage_completion_tokens is not None:
                ud = {}
                if usage_prompt_tokens is not None:
                    ud["prompt_tokens"] = usage_prompt_tokens
                if usage_completion_tokens is not None:
                    ud["completion_tokens"] = usage_completion_tokens

            generation = self._client.start_observation(
                name=trace_name,
                as_type="generation",
                input=messages,
                output=output_text,
                metadata=metadata or {},
                model=model,
                model_parameters=model_parameters or {},
                usage_details=ud,
                prompt=langfuse_managed_prompt,
            )
            generation.end()
            self._client.flush()
        except Exception as exc:
            logger.warning("Langfuse generation logging failed: %s", exc)


def build_langfuse_clients(
    settings: Optional[LangfuseSettings],
) -> Tuple[Optional[LangfusePromptClient], Optional[LangfuseGenerationObserver]]:
    """Construct clients when Langfuse is configured and the package is importable."""
    if settings is None:
        return None, None
    if _try_import_langfuse() is None:
        logger.warning("LANGFUSE_* is set but langfuse is not installed; skipping observability.")
        return None, None
    try:
        return LangfusePromptClient(settings), LangfuseGenerationObserver(settings)
    except Exception as exc:
        logger.warning("Langfuse client init failed: %s", exc)
        return None, None


def extract_openai_usage(response: Any) -> Tuple[Optional[int], Optional[int]]:
    """Read token counts from an OpenAI-compatible chat completion response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    pt = getattr(usage, "prompt_tokens", None)
    ct = getattr(usage, "completion_tokens", None)
    return (
        int(pt) if pt is not None else None,
        int(ct) if ct is not None else None,
    )
