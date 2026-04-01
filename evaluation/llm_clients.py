from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from openai import OpenAI

from app.utils.config import Settings


@dataclass(frozen=True)
class ConfigurableLlmClient:
    """OpenAI-compatible client that allows per-call model parameters."""

    settings: Settings

    def __post_init__(self) -> None:
        client = OpenAI(
            api_key=self.settings.ai_gateway_key,
            base_url=self.settings.ai_gateway_base_url,
        )
        object.__setattr__(self, "_client", client)

    def generate_text(
        self,
        *,
        prompt: str,
        model: str,
        temperature: float,
        max_output_tokens: int,
        timeout_seconds: float,
        system_message: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, str]:
        """Generate text using the supplied per-call settings."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        messages = []
        if system_message and system_message.strip():
            messages.append({"role": "system", "content": system_message.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_output_tokens,
            timeout=timeout_seconds,
            extra_headers=extra_headers,
        )
        text = self._extract_text(response)
        if not text:
            raise RuntimeError("The model returned an empty response.")
        return text, model

    @staticmethod
    def _extract_text(response: object) -> str:
        """Extract text from an OpenAI-compatible response object."""
        try:
            choices = getattr(response, "choices", None)
            if not choices:
                return ""
            message = getattr(choices[0], "message", None)
            if not message:
                return ""
            return (getattr(message, "content", "") or "").strip()
        except Exception:
            return ""