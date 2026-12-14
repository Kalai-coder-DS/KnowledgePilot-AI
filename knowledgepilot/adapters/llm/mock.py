"""Deterministic offline provider for tests and for running the app without a key.

It does not understand anything: it copies the first sentence of the first two
sources and cites them. The UI labels it clearly as test mode, so its output is never
mistaken for a real answer.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator

from knowledgepilot.services.prompts import INSUFFICIENT_PHRASE, REWRITE_MARKER

_SKIP = {
    "document",
    "documents",
    "these",
    "topics",
    "useful",
    "compare",
    "which",
    "would",
    "suggest",
    "discuss",
    "several",
    "instructions",
    "about",
}
_SOURCE = re.compile(r"^\[S(\d+)\][^\n]*\n(.*?)(?=^\[S\d+\]|^</sources>)", re.M | re.S)


class MockProvider:
    name = "mock"
    model = "mock-offline"

    def generate(self, system: str, prompt: str) -> str:
        if "suggest comparison topics" in system.lower():
            return self._topics(prompt)
        if "Partial summaries" in prompt:
            return self._combine(prompt)
        if re.search(r"^\[p\d+\]$", prompt, re.M):
            return self._summary(prompt)
        if "## Topic:" in prompt:
            return self._comparison(prompt)
        if REWRITE_MARKER in prompt:
            question = prompt.rsplit("Follow-up question:", 1)[-1]
            return question.strip().splitlines()[0]
        sources = _SOURCE.findall(prompt)
        if not sources:
            return INSUFFICIENT_PHRASE
        lines = []
        for marker, text in sources[:2]:
            lines.append(f"{self._first_sentence(text)} [S{marker}]")
        return "Answer:\n" + "\n".join(lines) + "\n\nInterpretation:\nNone"

    @staticmethod
    def _first_sentence(text: str) -> str:
        parts = re.split(r"(?<=[.!?])\s", " ".join(text.split()))
        return next((p for p in parts if len(p) >= 25), parts[0])

    def _topics(self, prompt: str) -> str:
        words = re.findall(r"[a-z]{5,}", prompt.lower())
        common = [w for w, _ in Counter(words).most_common(12) if w not in _SKIP][:4]
        return json.dumps([w.title() for w in common])

    def _comparison(self, prompt: str) -> str:
        topics = []
        for block in prompt.split("## Topic: ")[1:]:
            name, _, body = block.partition("\n")
            per_doc: dict[str, str] = {}
            for marker, letter, text in re.findall(
                r"^\[S(\d+)\] Document ([A-D])[^\n]*:\n([^\n]*)", body, re.M
            ):
                per_doc.setdefault(letter, f"{self._first_sentence(text)} [S{marker}]")
            letters = sorted(set(re.findall(r"^(?:\[S\d+\] )?Document ([A-D])", body, re.M)))
            documents = {x: per_doc.get(x, "Not covered.") for x in letters}
            status = "different" if len(per_doc) == len(letters) else "partial"
            if not per_doc:
                status = "not_found"
            summary = " ".join(v for v in per_doc.values())
            topics.append(
                {
                    "topic": name.strip(),
                    "status": status,
                    "summary": summary,
                    "documents": documents,
                }
            )
        overview = topics[0]["summary"] if topics else ""
        return json.dumps({"overview": overview, "topics": topics})

    def _summary(self, prompt: str) -> str:
        pages = re.findall(r"^\[p(\d+)\]\n(.*?)(?=^\[p\d+\]$|\Z)", prompt, re.M | re.S)
        points = [
            {"text": self._first_sentence(t), "pages": [int(n)]} for n, t in pages if t.strip()
        ]
        topics = [
            {"text": " ".join(t.split()[:3]), "pages": [int(n)]} for n, t in pages[:4] if t.strip()
        ]
        return json.dumps(
            {"summary": points[:2], "key_points": points[:8], "topics": topics, "key_terms": []}
        )

    def _combine(self, prompt: str) -> str:
        merged: dict[str, list] = {"summary": [], "key_points": [], "topics": [], "key_terms": []}
        for line in prompt.splitlines():
            if line.startswith("{"):
                data = json.loads(line)
                for key, items in merged.items():
                    items.extend(data.get(key, []))
        merged["summary"] = merged["summary"][:3]
        merged["key_points"] = merged["key_points"][:10]
        return json.dumps(merged)

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        text = self.generate(system, prompt)
        for i in range(0, len(text), 24):
            yield text[i : i + 24]
