"""Vector storage with ChromaDB (embedded, stored in data/chroma).

Only vectors and the metadata needed for filtering are stored here. Passage text
lives in SQLite, so there is a single copy of document content to delete.
Each embedding model gets its own collection, so vectors of different sizes or
meanings are never mixed.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path

_clients: dict[str, object] = {}
_clients_lock = threading.Lock()


def _client(path: Path):
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    key = str(path.resolve())
    with _clients_lock:
        if key not in _clients:
            path.mkdir(parents=True, exist_ok=True)
            _clients[key] = chromadb.PersistentClient(
                path=key, settings=ChromaSettings(anonymized_telemetry=False)
            )
        return _clients[key]


def collection_name(model_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name).strip("-._")[:50]
    return f"kp_chunks_{slug}"


@dataclass(frozen=True)
class VectorHit:
    chunk_id: str
    similarity: float  # cosine similarity, -1..1 (higher = closer in meaning)
    metadata: dict
    vector: list[float] | None = None  # only when requested (used for MMR)


class ChromaVectorStore:
    def __init__(self, path: Path, model_name: str) -> None:
        self.path = path
        self.name = collection_name(model_name)
        self._collection = _client(path).get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def upsert(self, ids: list[str], vectors: list[list[float]], metadatas: list[dict]) -> None:
        for start in range(0, len(ids), 500):
            end = start + 500
            self._collection.upsert(
                ids=ids[start:end], embeddings=vectors[start:end], metadatas=metadatas[start:end]
            )

    def query(
        self,
        vector: list[float],
        k: int,
        document_ids: list[str] | None = None,
        with_vectors: bool = False,
    ) -> list[VectorHit]:
        if self.count() == 0:
            return []
        where = None
        if document_ids is not None:
            if not document_ids:
                return []
            where = (
                {"document_id": document_ids[0]}
                if len(document_ids) == 1
                else {"document_id": {"$in": document_ids}}
            )
        include = ["distances", "metadatas"] + (["embeddings"] if with_vectors else [])
        result = self._collection.query(
            query_embeddings=[vector], n_results=k, where=where, include=include
        )
        ids = result["ids"][0]
        vectors = result["embeddings"][0] if with_vectors else [None] * len(ids)
        return [
            VectorHit(
                cid,
                1.0 - float(dist),
                meta or {},
                [float(x) for x in vec] if vec is not None else None,
            )
            for cid, dist, meta, vec in zip(
                ids, result["distances"][0], result["metadatas"][0], vectors, strict=True
            )
        ]

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._collection.count()

    def count_for_document(self, document_id: str) -> int:
        return len(self._collection.get(where={"document_id": document_id}, include=[])["ids"])
