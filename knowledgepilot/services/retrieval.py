"""Semantic retrieval: find the passages closest in meaning to a question."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from knowledgepilot.adapters.embedder import Embedder
from knowledgepilot.adapters.vector_store import ChromaVectorStore


@dataclass(frozen=True)
class RetrievedPassage:
    chunk_id: str
    document_id: str
    document_label: str
    page: int
    page_word: str  # "page" or "section"
    section: str | None
    text: str
    similarity: float


class RetrievalService:
    def __init__(
        self, conn: sqlite3.Connection, embedder: Embedder, store: ChromaVectorStore
    ) -> None:
        self.conn = conn
        self.embedder = embedder
        self.store = store

    def _scope(self, document_ids: list[str] | None, collection_id: int | None) -> list[str] | None:
        if collection_id is None:
            return document_ids
        rows = self.conn.execute(
            "SELECT id FROM documents WHERE collection_id = ?", (collection_id,)
        ).fetchall()
        in_collection = [r["id"] for r in rows]
        if document_ids is None:
            return in_collection
        return [d for d in document_ids if d in set(in_collection)]

    def search(
        self,
        query: str,
        k: int = 5,
        document_ids: list[str] | None = None,
        collection_id: int | None = None,
    ) -> list[RetrievedPassage]:
        if not query.strip():
            return []
        scope = self._scope(document_ids, collection_id)
        hits = self.store.query(self.embedder.embed_query(query.strip()), k, scope)
        if not hits:
            return []
        marks = ",".join("?" * len(hits))
        rows = self.conn.execute(
            "SELECT c.id, c.document_id, c.page_start, c.section, c.text, d.title,"  # noqa: S608
            " d.display_name, d.logical_pages FROM chunks c JOIN documents d"
            f" ON d.id = c.document_id WHERE c.id IN ({marks})",
            [h.chunk_id for h in hits],
        ).fetchall()
        by_id = {r["id"]: r for r in rows}
        passages = []
        for hit in hits:
            row = by_id.get(hit.chunk_id)
            if row is None:  # vector without a passage (should not happen); never show it
                continue
            passages.append(
                RetrievedPassage(
                    chunk_id=row["id"],
                    document_id=row["document_id"],
                    document_label=row["title"] or row["display_name"],
                    page=row["page_start"],
                    page_word="section" if row["logical_pages"] else "page",
                    section=row["section"],
                    text=row["text"],
                    similarity=round(hit.similarity, 4),
                )
            )
        return passages
