"""LLM providers. Select one with KP_LLM_PROVIDER in .env."""

from __future__ import annotations

from knowledgepilot.adapters.llm.base import LLMError, LLMProvider
from knowledgepilot.config import Settings


def create_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "mock":
        from knowledgepilot.adapters.llm.mock import MockProvider

        return MockProvider()
    if settings.llm_provider == "gemini":
        from knowledgepilot.adapters.llm.gemini import GeminiProvider

        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
        return GeminiProvider(
            key,
            settings.llm_model,
            settings.llm_timeout_s,
            fallback_models=settings.fallback_models,
        )
    raise LLMError(
        "NOT_AVAILABLE",
        f"The '{settings.llm_provider}' provider is not included in this version. "
        "Set KP_LLM_PROVIDER=gemini in .env.",
    )


__all__ = ["LLMError", "LLMProvider", "create_provider"]
