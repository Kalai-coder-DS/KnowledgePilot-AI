"""Embedding generation and vector indexing for processed documents."""

from __future__ import annotations

import logging
import sqlite3
import time
from array import array
from dataclasses import dataclass

from knowledgepilot.adapters.embedder import Embedder, EmbeddingError
from knowledgepilot.adapters.vector_store import ChromaVectorStore
from knowledgepilot.db import transaction

log = logging.getLogger("knowledgepilot.indexing")
BATCH = 32


def _to_blob(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def _from_blob(blob: bytes) -> list[float]:
    values = array("f")
    values.frombytes(blob)
    return values.tolist()


@dataclass(frozen=True)
class IndexResult:
    document_id: str
    ok: bool
    chunks: int = 0
    embedded: int = 0  # newly computed
    reused: int = 0  # taken from the cache
    error_code: str | None = None
    message: str | None = None
    duration_ms: int = 0


class IndexingService:
    def __init__(
        self, conn: sqlite3.Connection, embedder: Embedder, store: ChromaVectorStore
    ) -> None:
        self.conn = conn
        self.embedder = embedder
        self.store = store

    @property
    def model(self) -> str:
        return self.embedder.model_name

    def pending_ids(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT id FROM documents WHERE status = 'processed' ORDER BY processed_at, rowid"
        ).fetchall()
        return [r["id"] for r in rows]

    def mark_stale_models(self) -> int:
        """Documents indexed with a different embedding model need re-indexing."""
        with transaction(self.conn):
            cur = self.conn.execute(
                "UPDATE documents SET status='processed', indexed_at=NULL"
                " WHERE status='indexed' AND COALESCE(embed_model, '') != ?",
                (self.model,),
            )
        return cur.rowcount

    def _cached(self, hashes: list[str]) -> dict[str, list[float]]:
        if not hashes:
            return {}
        marks = ",".join("?" * len(hashes))
        rows = self.conn.execute(
            f"SELECT content_hash, vector FROM embedding_cache WHERE model = ?"  # noqa: S608
            f" AND content_hash IN ({marks})",
            (self.model, *hashes),
        ).fetchall()
        return {r["content_hash"]: _from_blob(r["vector"]) for r in rows}

    def index_document(self, doc_id: str) -> IndexResult:
        started = time.perf_counter()
        doc = self.conn.execute(
            "SELECT collection_id, file_type FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        if doc is None:
            return IndexResult(doc_id, False, error_code="NOT_FOUND")
        chunks = self.conn.execute(
            "SELECT id, ordinal, page_start, page_end, text, content_hash FROM chunks"
            " WHERE document_id = ? ORDER BY ordinal",
            (doc_id,),
        ).fetchall()
        if not chunks:
            return self._fail(doc_id, "NO_PASSAGES", "There are no passages to index.", started)

        self._progress(doc_id, "embedding", 0.7)
        embedded = reused = 0
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(chunks), BATCH):
                batch = chunks[start : start + BATCH]
                cached = self._cached([c["content_hash"] for c in batch])
                missing = [c for c in batch if c["content_hash"] not in cached]
                if missing:
                    new_vectors = self.embedder.embed_documents([c["text"] for c in missing])
                    with transaction(self.conn):
                        self.conn.executemany(
                            "INSERT OR REPLACE INTO embedding_cache (content_hash, model, vector)"
                            " VALUES (?, ?, ?)",
                            [
                                (c["content_hash"], self.model, _to_blob(v))
                                for c, v in zip(missing, new_vectors, strict=True)
                            ],
                        )
                    cached.update(
                        {c["content_hash"]: v for c, v in zip(missing, new_vectors, strict=True)}
                    )
                embedded += len(missing)
                reused += len(batch) - len(missing)
                vectors.extend(cached[c["content_hash"]] for c in batch)
                done = min(start + BATCH, len(chunks)) / len(chunks)
                self._progress(doc_id, "embedding", 0.7 + 0.25 * done)
        except EmbeddingError as exc:
            return self._fail(doc_id, "EMBEDDING_FAILED", str(exc), started)
        except Exception:
            log.exception("embedding failed id=%s", doc_id)
            return self._fail(
                doc_id,
                "EMBEDDING_FAILED",
                "The passages could not be converted for search.",
                started,
            )

        collection = doc["collection_id"] if doc["collection_id"] is not None else -1
        metadatas = [
            {
                "document_id": doc_id,
                "collection_id": collection,
                "file_type": doc["file_type"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "ordinal": c["ordinal"],
            }
            for c in chunks
        ]
        try:
            self.store.delete_document(doc_id)  # remove vectors from any earlier run
            self.store.upsert([c["id"] for c in chunks], vectors, metadatas)
        except Exception:
            log.exception("vector store write failed id=%s", doc_id)
            return self._fail(
                doc_id, "INDEX_FAILED", "The search index could not be updated.", started
            )

        duration = int((time.perf_counter() - started) * 1000)
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE documents SET status='indexed', progress=1, embed_model=?,"
                " indexed_at=datetime('now'), error_code=NULL, error_message=NULL WHERE id=?",
                (self.model, doc_id),
            )
            self.conn.execute(
                "INSERT INTO events (type, document_id, duration_ms, value)"
                " VALUES ('index_ok', ?, ?, ?)",
                (doc_id, duration, embedded),
            )
        log.info(
            "indexed id=%s chunks=%d embedded=%d reused=%d ms=%d",
            doc_id,
            len(chunks),
            embedded,
            reused,
            duration,
        )
        return IndexResult(doc_id, True, len(chunks), embedded, reused, duration_ms=duration)

    def _progress(self, doc_id: str, status: str, progress: float) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE documents SET status=?, progress=? WHERE id=?", (status, progress, doc_id)
            )

    def _fail(self, doc_id: str, code: str, message: str, started: float) -> IndexResult:
        duration = int((time.perf_counter() - started) * 1000)
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE documents SET status='failed', progress=0, error_code=?, error_message=?"
                " WHERE id=?",
                (code, message, doc_id),
            )
            self.conn.execute(
                "INSERT INTO events (type, document_id, duration_ms) VALUES ('index_fail', ?, ?)",
                (doc_id, duration),
            )
        log.warning("indexing failed id=%s code=%s", doc_id, code)
        return IndexResult(doc_id, False, error_code=code, message=message, duration_ms=duration)

    def remove_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)


def prune_embedding_cache(conn: sqlite3.Connection) -> int:
    """Delete cached vectors whose passage no longer exists in any document."""
    with transaction(conn):
        cur = conn.execute(
            "DELETE FROM embedding_cache WHERE content_hash NOT IN"
            " (SELECT DISTINCT content_hash FROM chunks)"
        )
    return cur.rowcount
