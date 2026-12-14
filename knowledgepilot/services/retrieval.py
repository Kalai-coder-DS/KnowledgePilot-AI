"""Semantic retrieval: find the passages closest in meaning to a question.

Pipeline (each step can be explained and tested on its own):

1. Embed the query with the same model used for the passages.
2. Fetch ``candidates`` nearest passages from Chroma, limited to the chosen
   documents or collection.
3. Choose the final ``top_k`` with one strategy:
   - similarity: keep the closest ones;
   - mmr: Maximal Marginal Relevance, trading a little closeness for variety so
     near-duplicate passages do not crowd out other evidence;
   - rerank: a cross-encoder rescores the candidates (falls back to similarity
     if the model cannot be loaded, and says so).
4. Compare the best similarity with the threshold. Below it, the evidence is
   marked insufficient so later phases can refuse instead of guessing.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass, field, replace

from knowledgepilot.adapters.embedder import Embedder
from knowledgepilot.adapters.reranker import Reranker, RerankError
from knowledgepilot.adapters.vector_store import ChromaVectorStore, VectorHit
from knowledgepilot.config import RetrievalStrategy
from knowledgepilot.db import transaction

log = logging.getLogger("knowledgepilot.retrieval")

STRATEGY_LABELS: dict[str, str] = {
    "similarity": "Closest meaning",
    "mmr": "Closest meaning, more variety (MMR)",
    "rerank": "Closest meaning, then reranked",
}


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
    page_end: int = 0
    rank: int = 0
    rerank_score: float | None = None


@dataclass(frozen=True)
class SearchOutcome:
    query: str
    passages: list[RetrievedPassage]
    strategy: str  # strategy actually used
    candidates: int  # how many passages were considered
    best_similarity: float | None
    threshold: float
    duration_ms: int
    notes: list[str] = field(default_factory=list)

    @property
    def sufficient(self) -> bool:
        """True when at least one passage is close enough to rely on."""
        return self.best_similarity is not None and self.best_similarity >= self.threshold


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def mmr_select(hits: list[VectorHit], k: int, lambda_: float) -> list[VectorHit]:
    """Greedy Maximal Marginal Relevance over normalised vectors.

    score = lambda * similarity_to_query - (1 - lambda) * max similarity to already chosen
    """
    if any(h.vector is None for h in hits):
        raise ValueError("MMR needs candidate vectors")
    remaining = list(hits)
    chosen: list[VectorHit] = []
    while remaining and len(chosen) < k:
        best, best_score = None, float("-inf")
        for h in remaining:
            redundancy = max((_dot(h.vector, c.vector) for c in chosen), default=0.0)
            score = lambda_ * h.similarity - (1 - lambda_) * redundancy
            if score > best_score:
                best, best_score = h, score
        chosen.append(best)
        remaining.remove(best)
    return chosen


class RetrievalService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: Embedder,
        store: ChromaVectorStore,
        reranker: Reranker | None = None,
        *,
        candidates: int = 20,
        top_k: int = 5,
        threshold: float = 0.45,
        strategy: RetrievalStrategy = "similarity",
        mmr_lambda: float = 0.7,
        log_events: bool = True,
    ) -> None:
        self.conn = conn
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.candidates = candidates
        self.top_k = top_k
        self.threshold = threshold
        self.strategy = strategy
        self.mmr_lambda = mmr_lambda
        self.log_events = log_events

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

    def _passages(self, hits: list[VectorHit]) -> list[RetrievedPassage]:
        if not hits:
            return []
        marks = ",".join("?" * len(hits))
        rows = self.conn.execute(
            "SELECT c.id, c.document_id, c.page_start, c.page_end, c.section, c.text,"  # noqa: S608
            " d.title, d.display_name, d.logical_pages FROM chunks c JOIN documents d"
            f" ON d.id = c.document_id WHERE c.id IN ({marks})",
            [h.chunk_id for h in hits],
        ).fetchall()
        by_id = {r["id"]: r for r in rows}
        passages = []
        for hit in hits:
            row = by_id.get(hit.chunk_id)
            if row is None:  # vector without a passage (should not happen); never show it
                log.warning("orphan vector skipped id=%s", hit.chunk_id)
                continue
            passages.append(
                RetrievedPassage(
                    chunk_id=row["id"],
                    document_id=row["document_id"],
                    document_label=row["title"] or row["display_name"],
                    page=row["page_start"],
                    page_end=row["page_end"],
                    page_word="section" if row["logical_pages"] else "page",
                    section=row["section"],
                    text=row["text"],
                    similarity=round(hit.similarity, 4),
                )
            )
        return passages

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        candidates: int | None = None,
        strategy: RetrievalStrategy | None = None,
        threshold: float | None = None,
        document_ids: list[str] | None = None,
        collection_id: int | None = None,
    ) -> SearchOutcome:
        started = time.perf_counter()
        query = query.strip()
        k = top_k or self.top_k
        n = max(candidates or self.candidates, k)
        used = strategy or self.strategy
        limit = self.threshold if threshold is None else threshold
        notes: list[str] = []
        if not query:
            return SearchOutcome(query, [], used, 0, None, limit, 0)

        scope = self._scope(document_ids, collection_id)
        hits = self.store.query(
            self.embedder.embed_query(query), n, scope, with_vectors=(used == "mmr")
        )
        passages = self._passages(hits)
        best = max((p.similarity for p in passages), default=None)

        if used == "mmr" and passages:
            vectors = {h.chunk_id: h for h in hits}
            kept = {p.chunk_id for p in passages}
            chosen = mmr_select([vectors[c] for c in vectors if c in kept], k, self.mmr_lambda)
            order = {h.chunk_id: i for i, h in enumerate(chosen)}
            passages = sorted(
                (p for p in passages if p.chunk_id in order), key=lambda p: order[p.chunk_id]
            )
        elif used == "rerank" and passages:
            try:
                if self.reranker is None:
                    raise RerankError("No reranking model is configured.")
                scores = self.reranker.score(query, [p.text for p in passages])
                passages = [
                    replace(p, rerank_score=round(s, 4))
                    for s, p in sorted(
                        zip(scores, passages, strict=True), key=lambda x: x[0], reverse=True
                    )
                ][:k]
            except RerankError as exc:
                notes.append(f"{exc} Showing passages by similarity instead.")
                used = "similarity"
                passages = passages[:k]
        else:
            passages = passages[:k]

        passages = [replace(p, rank=i + 1) for i, p in enumerate(passages)]
        duration = int((time.perf_counter() - started) * 1000)
        if self.log_events:
            with transaction(self.conn):
                self.conn.execute(
                    "INSERT INTO events (type, duration_ms, value) VALUES ('search', ?, ?)",
                    (duration, best),
                )
        log.info(
            "search strategy=%s candidates=%d returned=%d best=%s ms=%d",
            used,
            len(hits),
            len(passages),
            best,
            duration,
        )  # the query text itself is never logged
        return SearchOutcome(query, passages, used, len(hits), best, limit, duration, notes)

    def search(
        self,
        query: str,
        k: int = 5,
        document_ids: list[str] | None = None,
        collection_id: int | None = None,
    ) -> list[RetrievedPassage]:
        """Plain similarity search (kept for simple callers)."""
        return self.retrieve(
            query,
            top_k=k,
            candidates=k,
            strategy="similarity",
            document_ids=document_ids,
            collection_id=collection_id,
        ).passages
