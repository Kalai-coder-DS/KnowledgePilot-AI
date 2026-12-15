"""Text embedding models.

The default model, BAAI/bge-small-en-v1.5, runs locally on the CPU. It turns each
passage into 384 numbers that describe its meaning; passages with similar meaning
get similar numbers. Documents never leave the computer for this step.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
from typing import Protocol

log = logging.getLogger("knowledgepilot.embedder")

# bge models are trained to receive this instruction before a search query
# (not before passages). It improves retrieval quality.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingError(Exception):
    pass


class Embedder(Protocol):
    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around sentence-transformers, CPU only."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()
        self._dimension: int | None = None

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
                    self._model = SentenceTransformer(self.model_name, device="cpu")
                    # Newer sentence-transformers renamed this method; support both names.
                    get_dim = (
                        getattr(self._model, "get_embedding_dimension", None)
                        or self._model.get_sentence_embedding_dimension
                    )
                    self._dimension = get_dim()
                except Exception as exc:
                    raise EmbeddingError(
                        "The embedding model could not be loaded. The first run downloads it "
                        "(about 130 MB), so check your internet connection and try again."
                    ) from exc
                log.info("embedding model loaded name=%s dim=%s", self.model_name, self._dimension)
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load()
        return int(self._dimension)

    def _prefix(self) -> str:
        return BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        vector = model.encode(
            [self._prefix() + text], normalize_embeddings=True, convert_to_numpy=True
        )
        return vector[0].tolist()


class HashingEmbedder:
    """Deterministic word-hashing embedder for tests and offline development.

    It only captures shared words, not meaning, so it is never used for real answers.
    """

    model_name = "hashing-test"

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
            vec[h % self.dimension] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def create_embedder(model_name: str) -> Embedder:
    if model_name == HashingEmbedder.model_name:
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
