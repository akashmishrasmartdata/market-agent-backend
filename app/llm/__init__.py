"""The agent's LLM: Claude by default (LLM_PROVIDER=anthropic), or OpenAI / a local Ollama model."""

from __future__ import annotations

from typing import Optional

from .. import config
from .base import LLM, LlmError


def make_llm(provider: Optional[str] = None, model: Optional[str] = None) -> LLM:
    provider = (provider or config.LLM_PROVIDER).lower()
    model = model if model is not None else config.LLM_MODEL
    if provider == "anthropic":
        from .anthropic_llm import AnthropicLLM

        return AnthropicLLM(model=model)
    if provider in ("openai", "ollama"):
        from .openai_llm import OpenAILLM

        return OpenAILLM(provider=provider, model=model)
    raise LlmError(f"unknown LLM_PROVIDER {provider!r} (anthropic, openai, ollama)")


__all__ = ["LLM", "LlmError", "make_llm"]
