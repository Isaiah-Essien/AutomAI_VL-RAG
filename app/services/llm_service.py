from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from openai import OpenAI

from app.integrations.langfuse_integration import extract_openai_usage
from app.utils.config import Settings

if TYPE_CHECKING:
    from app.integrations.langfuse_integration import LangfuseGenerationObserver

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LlmService:
    """
    LLM wrapper for Vercel AI Gateway with primary+fallback failover.

    Failover policy:
    - Attempt primary model with primary timeout.
    - On timeout or request failure, retry the same prompt with fallback model
      using fallback timeout.

    Optional ``generation_observer`` records completions to Langfuse (tokens + model).
    """

    settings: Settings
    generation_observer: Optional["LangfuseGenerationObserver"] = None

    def __post_init__(self) -> None:
        primary_client = OpenAI(
            api_key=self.settings.ai_gateway_key,
            base_url=self.settings.ai_gateway_base_url,
            timeout=self.settings.llm.primary_timeout_seconds,
        )
        fallback_client = OpenAI(
            api_key=self.settings.ai_gateway_key,
            base_url=self.settings.ai_gateway_base_url,
            timeout=self.settings.llm.fallback_timeout_seconds,
        )
        object.__setattr__(self, "_primary_client", primary_client)
        object.__setattr__(self, "_fallback_client", fallback_client)

    def generate_text(
        self,
        *,
        prompt: str,
        system_message: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        trace_name: str = "generate_text",
        trace_metadata: Optional[Dict[str, Any]] = None,
        langfuse_managed_prompt: Optional[Any] = None,
    ) -> Tuple[str, str]:
        """
        Generate text with primary model and fallback on failure.

        Args:
            prompt: The prompt content.
            system_message: Optional system instructions.
            extra_headers: Optional gateway headers for routing/telemetry.
            trace_name: Langfuse trace name (ignored when observability disabled).
            trace_metadata: Optional metadata (e.g. las_id, prompt_source) for Langfuse.
            langfuse_managed_prompt: Prompt object from Langfuse ``get_prompt`` when the user
                message was compiled remotely; links the generation to prompt analytics.

        Returns:
            Tuple[str, str]: (generated_text, model_used)

        Raises:
            ValueError: If prompt is empty.
            RuntimeError: If both model calls fail or return empty.
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        cfg = self.settings.llm
        messages = []
        if system_message and system_message.strip():
            messages.append({"role": "system", "content": system_message.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        primary_error: Exception | None = None

        try:
            resp = self._primary_client.chat.completions.create(
                model=cfg.primary_model,
                messages=messages,
                temperature=cfg.temperature,
                max_tokens=cfg.max_output_tokens,
                extra_headers=extra_headers,
            )
            text = self._extract_text(resp)
            if not text:
                raise RuntimeError("Primary model returned an empty response.")
            self._maybe_record_observability(
                model=cfg.primary_model,
                messages=messages,
                output_text=text,
                response=resp,
                trace_name=trace_name,
                trace_metadata=trace_metadata,
                langfuse_managed_prompt=langfuse_managed_prompt,
            )
            return text, cfg.primary_model
        except Exception as exc:
            primary_error = exc
            logger.warning("Primary LLM call failed for model=%s: %s", cfg.primary_model, exc)

        try:
            resp = self._fallback_client.chat.completions.create(
                model=cfg.fallback_model,
                messages=messages,
                temperature=cfg.temperature,
                max_tokens=cfg.max_output_tokens,
                extra_headers=extra_headers,
            )
            text = self._extract_text(resp)
            if not text:
                raise RuntimeError("Fallback model returned an empty response.")
            meta = dict(trace_metadata or {})
            meta["failover_from_primary"] = True
            self._maybe_record_observability(
                model=cfg.fallback_model,
                messages=messages,
                output_text=text,
                response=resp,
                trace_name=trace_name,
                trace_metadata=meta,
                langfuse_managed_prompt=langfuse_managed_prompt,
            )
            return text, cfg.fallback_model
        except Exception as exc:
            logger.error("Fallback LLM call failed for model=%s: %s", cfg.fallback_model, exc)
            raise RuntimeError(
                f"Both primary and fallback LLM calls failed. Primary error: {primary_error!r}. Fallback error: {exc!r}."
            ) from exc

    def _maybe_record_observability(
        self,
        *,
        model: str,
        messages: list,
        output_text: str,
        response: Any,
        trace_name: str,
        trace_metadata: Optional[Dict[str, Any]],
        langfuse_managed_prompt: Optional[Any] = None,
    ) -> None:
        obs = self.generation_observer
        if obs is None:
            return
        pt, ct = extract_openai_usage(response)
        obs.record_completion(
            trace_name=trace_name,
            model=model,
            messages=messages,
            output_text=output_text,
            usage_prompt_tokens=pt,
            usage_completion_tokens=ct,
            metadata=trace_metadata,
            model_parameters={
                "temperature": self.settings.llm.temperature,
                "max_tokens": self.settings.llm.max_output_tokens,
            },
            langfuse_managed_prompt=langfuse_managed_prompt,
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        """
        Extract assistant content from an OpenAI-compatible response.
        """
        try:
            choices = getattr(response, "choices", None)
            if not choices:
                return ""
            msg = getattr(choices[0], "message", None)
            if not msg:
                return ""
            return (getattr(msg, "content", "") or "").strip()
        except Exception:
            return ""
