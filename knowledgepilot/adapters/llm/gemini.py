"""Google Gemini through the official ``google-genai`` SDK.

The API key is read from settings (``GEMINI_API_KEY`` in .env) and is never logged.
Prompts and answers are not logged either. Rate-limit and server errors are retried
with exponential backoff. If the model stays busy, out of quota or unavailable, the
backup models from ``KP_LLM_FALLBACK_MODELS`` are tried in order. Everything else
becomes an ``LLMError`` with a plain message.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Iterator

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from knowledgepilot.adapters.llm.base import LLMError

log = logging.getLogger("knowledgepilot.llm")

_RETRYABLE = {"QUOTA", "SERVER", "NETWORK"}
# Errors that are specific to one model, so a backup model may still work.
_FALLBACK_ON = {"QUOTA", "SERVER", "MODEL_NOT_FOUND"}


def _translate(exc: Exception, model: str) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    from google.genai import errors

    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        text = str(exc).lower()
        if code in (401, 403) or (code == 400 and "api key" in text):
            return LLMError(
                "AUTH",
                "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file "
                "and restart the app.",
            )
        if code == 404:
            return LLMError(
                "MODEL_NOT_FOUND",
                f"The model '{model}' is not available for this API key. Set KP_LLM_MODEL "
                "in .env to a current model (for example gemini-3.8-flash) and restart.",
            )
        if code == 429:
            return LLMError(
                "QUOTA",
                f"Gemini's rate limit or daily quota for '{model}' was reached. Wait a "
                "minute and try again, add backup models to KP_LLM_FALLBACK_MODELS, or "
                "check your limits in Google AI Studio.",
            )
        if code and code >= 500:
            return LLMError(
                "SERVER",
                f"Gemini's '{model}' model is temporarily unavailable (busy). Try again "
                "shortly, or add backup models to KP_LLM_FALLBACK_MODELS in .env.",
            )
        return LLMError("UNKNOWN", f"Gemini returned an error (code {code}).")
    name = type(exc).__name__.lower()
    if any(k in name for k in ("connect", "timeout", "network", "transport")):
        return LLMError(
            "NETWORK", "Could not reach Gemini. Check your internet connection and try again."
        )
    log.exception("unexpected Gemini failure")
    return LLMError("UNKNOWN", "The answer could not be generated because of an unexpected error.")


def _should_retry(exc: BaseException) -> bool:
    return isinstance(exc, LLMError) and exc.code in _RETRYABLE


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: int = 60,
        attempts: int = 3,
        backoff_s: float = 2.0,
        fallback_models: tuple[str, ...] = (),
    ) -> None:
        if not api_key.strip():
            raise LLMError(
                "MISSING_KEY",
                "No Gemini API key found. Copy .env.example to .env, set GEMINI_API_KEY, "
                "and restart the app.",
            )
        from google import genai
        from google.genai import types

        self.model = model
        self.models = tuple(dict.fromkeys([model, *(m for m in fallback_models if m)]))
        self.last_model = model  # the model that produced the most recent reply
        self._types = types
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000)
        )
        self._retry = retry(
            retry=retry_if_exception(_should_retry),
            stop=stop_after_attempt(attempts),
            wait=wait_exponential(multiplier=backoff_s, min=backoff_s, max=20),
            reraise=True,
        )

    def _config(self, system: str):
        return self._types.GenerateContentConfig(system_instruction=system)

    @staticmethod
    def _check_blocked(response) -> None:
        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise LLMError("BLOCKED", "Gemini declined to answer this request (safety filter).")

    def _with_fallback(self, attempt):
        """Run ``attempt(model)`` on each model in turn until one succeeds."""
        last: LLMError | None = None
        for i, model in enumerate(self.models):
            try:
                result = self._retry(lambda m=model: attempt(m))()
            except LLMError as exc:
                if exc.code not in _FALLBACK_ON or i == len(self.models) - 1:
                    raise
                log.warning("model %s failed (%s); trying %s", model, exc.code, self.models[i + 1])
                last = exc
                continue
            self.last_model = model
            return result
        raise last or LLMError("UNKNOWN", "No Gemini model is configured.")

    def generate(self, system: str, prompt: str) -> str:
        def call(model: str) -> str:
            try:
                response = self._client.models.generate_content(
                    model=model, contents=prompt, config=self._config(system)
                )
            except Exception as exc:
                raise _translate(exc, model) from exc
            self._check_blocked(response)
            text = response.text or ""
            if not text.strip():
                raise LLMError("EMPTY", "Gemini returned an empty answer. Please try again.")
            return text

        return self._with_fallback(call)

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Yield text as it arrives. Retries and fallbacks only happen before the first text."""

        def start(model: str):
            try:
                iterator = iter(
                    self._client.models.generate_content_stream(
                        model=model, contents=prompt, config=self._config(system)
                    )
                )
                first = next(iterator, None)
            except Exception as exc:
                raise _translate(exc, model) from exc
            return iterator, first

        iterator, first = self._with_fallback(start)
        produced = False
        chunks = itertools.chain([first], iterator) if first is not None else iterator
        try:
            for chunk in chunks:
                self._check_blocked(chunk)
                if chunk.text:
                    produced = True
                    yield chunk.text
        except LLMError:
            raise
        except Exception as exc:
            raise _translate(exc, self.last_model) from exc
        if not produced:
            raise LLMError("EMPTY", "Gemini returned an empty answer. Please try again.")
