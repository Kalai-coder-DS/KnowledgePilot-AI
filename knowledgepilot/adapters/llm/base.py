"""The small interface every LLM provider implements.

The rest of the app only calls ``generate`` and ``stream``, so the provider can be
switched with one line in .env, and tests use an offline mock instead of a paid API.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol


class LLMError(Exception):
    """A provider failure with a stable code and a message that is safe to show."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# Codes: MISSING_KEY, AUTH, QUOTA, MODEL_NOT_FOUND, SERVER, NETWORK, BLOCKED, EMPTY,
#        NOT_AVAILABLE, UNKNOWN


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, system: str, prompt: str) -> str: ...

    def stream(self, system: str, prompt: str) -> Iterator[str]: ...
