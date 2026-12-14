"""Deterministic offline provider for tests and for running the app without a key.

It does not understand anything: it copies the first sentence of the first two
sources and cites them. The UI labels it clearly as test mode, so its output is never
mistaken for a real answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from knowledgepilot.services.prompts import INSUFFICIENT_PHRASE, REWRITE_MARKER

_SOURCE = re.compile(r"^\[S(\d+)\][^\n]*\n(.*?)(?=^\[S\d+\]|^</sources>)", re.M | re.S)


class MockProvider:
    name = "mock"
    model = "mock-offline"

    def generate(self, system: str, prompt: str) -> str:
        if REWRITE_MARKER in prompt:
            question = prompt.rsplit("Follow-up question:", 1)[-1]
            return question.strip().splitlines()[0]
        sources = _SOURCE.findall(prompt)
        if not sources:
            return INSUFFICIENT_PHRASE
        lines = []
        for marker, text in sources[:2]:
            sentence = re.split(r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0]
            lines.append(f"{sentence} [S{marker}]")
        return "Answer:\n" + "\n".join(lines) + "\n\nInterpretation:\nNone"

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        text = self.generate(system, prompt)
        for i in range(0, len(text), 24):
            yield text[i : i + 24]
