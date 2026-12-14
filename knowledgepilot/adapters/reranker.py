"""Optional second-pass reranking with a cross-encoder.

A bi-encoder (the embedding model) compares a question and a passage as two separate
vectors. A cross-encoder reads them together, which is slower but usually orders the
best few passages more accurately. It only rescores the ~20 candidates, so it stays
practical on a CPU. The model (about 90 MB) downloads on first use.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from typing import Protocol

log = logging.getLogger("knowledgepilot.reranker")


class RerankError(Exception):
    pass


class Reranker(Protocol):
    model_name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name, device="cpu")
                except Exception as exc:
                    raise RerankError(
                        "The reranking model could not be loaded. The first use downloads it "
                        "(about 90 MB), so check your internet connection."
                    ) from exc
                log.info("reranker loaded name=%s", self.model_name)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        model = self._load()
        raw = model.predict([(query, t) for t in texts], show_progress_bar=False)
        # Logits -> 0..1 so scores are easier to read; the order is unchanged.
        return [1.0 / (1.0 + math.exp(-float(x))) for x in raw]


class WordOverlapReranker:
    """Offline stand-in for tests: share of query words found in the passage."""

    model_name = "word-overlap-test"

    def score(self, query: str, texts: list[str]) -> list[float]:
        words = set(re.findall(r"[a-z0-9]+", query.lower()))
        out = []
        for t in texts:
            found = set(re.findall(r"[a-z0-9]+", t.lower()))
            out.append(len(words & found) / len(words) if words else 0.0)
        return out


def create_reranker(model_name: str) -> Reranker:
    if model_name == WordOverlapReranker.model_name:
        return WordOverlapReranker()
    return CrossEncoderReranker(model_name)
