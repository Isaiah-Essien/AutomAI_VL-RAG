from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI

from app.utils.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LlmService:
    """
    LLM wrapper for Vercel AI Gateway with primary+fallback failover.

    Failover policy:
    - Attempt primary model with primary timeout.
    - On timeout or request failure, retry the same prompt with fallback model
      using fallback timeout.

    Note:
    - "Continue from where it timed out" is not reliably possible without streaming
      and persisting partial output. This implementation retries on fallback.
    """

    settings: Settings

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
    ) -> Tuple[str, str]:
        """
        Generate text with primary model and fallback on failure.

        Args:
            prompt: The prompt content.
            system_message: Optional system instructions.
            extra_headers: Optional gateway headers for routing/telemetry.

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

        # Primary attempt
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
            return text, cfg.primary_model
        except Exception as exc:
            primary_error = exc
            logger.warning("Primary LLM call failed for model=%s: %s", cfg.primary_model, exc)

        # Fallback attempt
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
            return text, cfg.fallback_model
        except Exception as exc:
            logger.error("Fallback LLM call failed for model=%s: %s", cfg.fallback_model, exc)
            raise RuntimeError(
                f"Both primary and fallback LLM calls failed. Primary error: {primary_error!r}. Fallback error: {exc!r}."
            ) from exc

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
