"""Phase 6: the retrieval pipeline end to end, plus the evaluation harness (offline)."""

from pathlib import Path

import pytest

from knowledgepilot.adapters.embedder import HashingEmbedder
from knowledgepilot.adapters.reranker import RerankError, WordOverlapReranker
from knowledgepilot.adapters.vector_store import ChromaVectorStore
from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.evaluation import evaluate, render_report
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.services.ingestion import IngestionService
from knowledgepilot.services.retrieval import RetrievalService
from tests.fixtures.factory import make_pdf

ROOT = Path(__file__).resolve().parents[2]

PAGES = [
    "Employees receive twenty days of annual leave every calendar year.",
    "Annual leave requests need approval ten days before the annual leave starts.",
    "Remote work is allowed two days per week with manager approval.",
    "Expense claims must be submitted within thirty days with receipts.",
]


@pytest.fixture
def svc():
    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    e = HashingEmbedder()
    store = ChromaVectorStore(s.chroma_dir, e.model_name)
    docs = DocumentService(conn, s, vector_cleanup=store.delete_document)
    ing = IngestionService(conn, s, store.delete_document, IndexingService(conn, e, store))
    doc_id = docs.add_upload("policy.pdf", make_pdf(PAGES)).document_id
    assert ing.process(doc_id).ok
    service = RetrievalService(conn, e, store, WordOverlapReranker(), threshold=0.3)
    yield service, doc_id
    conn.close()


def test_similarity_returns_ranked_passages_with_pages(svc):
    service, doc_id = svc
    out = service.retrieve("annual leave days", top_k=3)
    assert out.strategy == "similarity" and out.candidates == 4
    assert [p.rank for p in out.passages] == [1, 2, 3]
    assert out.passages[0].page in (1, 2) and out.passages[0].document_id == doc_id
    sims = [p.similarity for p in out.passages]
    assert sims == sorted(sims, reverse=True)
    assert out.best_similarity == sims[0] and out.sufficient


def test_mmr_and_rerank_strategies(svc):
    service, _ = svc
    mmr = service.retrieve("annual leave", top_k=2, strategy="mmr")
    assert mmr.strategy == "mmr" and len(mmr.passages) == 2
    rr = service.retrieve("expense claims receipts", top_k=2, strategy="rerank")
    assert rr.strategy == "rerank" and rr.passages[0].page == 4
    assert rr.passages[0].rerank_score == 1.0


def test_rerank_falls_back_with_a_note(svc):
    service, _ = svc

    class Broken:
        model_name = "broken"

        def score(self, q, texts):
            raise RerankError("The reranking model could not be loaded.")

    service.reranker = Broken()
    out = service.retrieve("annual leave", top_k=2, strategy="rerank")
    assert out.strategy == "similarity" and len(out.passages) == 2
    assert "could not be loaded" in out.notes[0]


def test_threshold_marks_weak_evidence(svc):
    service, _ = svc
    out = service.retrieve("quantum chromodynamics lattice", threshold=0.9)
    assert not out.sufficient
    assert service.retrieve("   ").passages == []


def test_scope_and_events(svc):
    service, _ = svc
    assert service.retrieve("annual leave", document_ids=["nope"]).passages == []
    service.retrieve("annual leave")
    n = service.conn.execute("SELECT COUNT(*) FROM events WHERE type='search'").fetchone()[0]
    assert n >= 2


def test_evaluation_harness_runs_offline():
    s = get_settings()
    msgs = []
    dataset, results = evaluate(
        ROOT / "eval",
        s,
        HashingEmbedder(),
        WordOverlapReranker(),
        chunk_sizes=(800,),
        overlaps=(150,),
        progress=msgs.append,
    )
    assert [r.strategy for r in results] == ["similarity", "mmr", "rerank"]
    assert all(len(r.runs) == 60 for r in results)
    report = render_report(dataset, results, "hashing-test", "word-overlap-test", s)
    assert "| 800 | 150 | similarity |" in report and "Best configuration" in report
    assert "Similarity threshold" in report


def test_answer_evaluation_harness_runs_offline():
    from knowledgepilot.adapters.llm.mock import MockProvider
    from knowledgepilot.evaluation import evaluate_answers, render_answer_report

    s = get_settings()
    dataset, runs = evaluate_answers(
        ROOT / "eval", s, HashingEmbedder(), MockProvider(), limit=12, progress=lambda m: None
    )
    assert len(runs) == 12 and all(r.error is None for r in runs)
    report = render_answer_report(dataset, runs, "mock / mock-offline", s)
    assert "Unanswerable questions refused" in report and "| q01 | single |" in report
