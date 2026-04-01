"""
Defaults for the evaluation LLM judge (Vercel AI Gateway).

When ``EVALUATION_JUDGE_MODEL`` is unset, we use a strong gateway model suitable for
rubric scoring. Override via environment for cost, availability, or A/B tests.

See: https://vercel.com/ai-gateway/models (dynamic list: https://ai-gateway.vercel.sh/v1/models).
"""
from __future__ import annotations

# Provider/model id for OpenAI-compatible chat completions on the gateway.
# Alternatives (set ``EVALUATION_JUDGE_MODEL``): ``anthropic/claude-opus-4.6``, ``openai/gpt-5.4``, etc.
DEFAULT_EVALUATION_JUDGE_MODEL = "openai/gpt-5.4"
