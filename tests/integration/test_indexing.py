"""Phase 5: embeddings, vector storage, indexing and retrieval (offline embedder)."""

import time

import pytest

from knowledgepilot.adapters.embedder import (
    BGE_QUERY_PREFIX,
    EmbeddingError,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
)
from knowledgepilot.adapters.vector_store import ChromaVectorStore, collection_name
from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.services.ingestion import IngestionService
from knowledgepilot.services.retrieval import RetrievalService
from knowledgepilot.services.worker import ProcessingWorker
from tests.fixtures.factory import make_docx_with_structure, make_pdf

HR_PAGES = [
    "Employees receive twenty days of annual leave every calendar year.",
    "Remote work is allowed two days per week with manager approval.",
    "Expense claims must be submitted within thirty days with receipts.",
]
FINANCE_PAGES = [
    "Quarterly revenue grew because of strong cloud subscription sales.",
    "Operating costs fell after the data centre consolidation project.",
]


@pytest.fixture
def env():
    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    embedder = HashingEmbedder()
    store = ChromaVectorStore(s.chroma_dir, embedder.model_name)
    indexer = IndexingService(conn, embedder, store)
    docs = DocumentService(conn, s, vector_cleanup=store.delete_document)
    ing = IngestionService(conn, s, vector_cleanup=store.delete_document, indexer=indexer)
    yield docs, ing, indexer, RetrievalService(conn, embedder, store), store
    conn.close()


def add(docs, name, data, collection_id=None):
    out = docs.add_upload(name, data, collection_id=collection_id)
    assert out.result == "added", out.message
    return out.document_id


# ---------- embedder ----------


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed_documents(["annual leave policy", "annual leave policy"])
    assert a == b and len(a) == 384
    assert abs(sum(v * v for v in a) - 1.0) < 1e-6
    q = e.embed_query("leave")
    assert sum(x * y for x, y in zip(a, q, strict=True)) > 0


def test_create_embedder_picks_hashing_for_tests_and_is_lazy_for_real_model():
    assert isinstance(create_embedder("hashing-test"), HashingEmbedder)
    real = create_embedder("BAAI/bge-small-en-v1.5")
    assert isinstance(real, SentenceTransformerEmbedder)
    assert real._model is None  # nothing downloaded until first use
    assert real._prefix() == BGE_QUERY_PREFIX


def test_real_model_load_failure_gives_plain_message(monkeypatch):
    import sentence_transformers

    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", boom)
    with pytest.raises(EmbeddingError, match="first run downloads"):
        SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5").embed_query("x")


# ---------- vector store ----------


def test_collection_name_is_valid_for_chroma():
    name = collection_name("BAAI/bge-small-en-v1.5")
    assert name.startswith("kp_chunks_") and "/" not in name
    assert len(collection_name("x")) >= 3


def test_vector_store_query_filter_and_delete(tmp_path):
    e = HashingEmbedder()
    store = ChromaVectorStore(tmp_path / "chroma", e.model_name)
    texts = ["annual leave days", "cloud revenue growth", "leave approval form"]
    meta = [
        {
            "document_id": d,
            "collection_id": -1,
            "file_type": "txt",
            "page_start": 1,
            "page_end": 1,
            "ordinal": i,
        }
        for i, d in enumerate(["a", "b", "a"])
    ]
    store.upsert(["c1", "c2", "c3"], e.embed_documents(texts), meta)
    assert store.count() == 3 and store.count_for_document("a") == 2
    hits = store.query(e.embed_query("annual leave"), 2, None)
    assert hits[0].chunk_id == "c1" and 0 < hits[0].similarity <= 1.0001
    only_b = store.query(e.embed_query("annual leave"), 5, ["b"])
    assert [h.chunk_id for h in only_b] == ["c2"]
    assert store.query(e.embed_query("leave"), 5, []) == []
    store.delete_document("a")
    assert store.count() == 1


# ---------- indexing ----------


def test_processing_indexes_document_and_records_model(env):
    docs, ing, _, _, store = env
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    assert ing.process(doc_id).ok
    doc = docs.get(doc_id)
    assert doc.status == "indexed" and doc.progress == 1
    row = docs.conn.execute(
        "SELECT embed_model, indexed_at FROM documents WHERE id=?", (doc_id,)
    ).fetchone()
    assert row["embed_model"] == "hashing-test" and row["indexed_at"]
    assert store.count_for_document(doc_id) == doc.chunk_count > 0
    cached = docs.conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0]
    assert cached == doc.chunk_count


def test_reindex_reuses_cache(env):
    docs, ing, indexer, _, store = env
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    ing.process(doc_id)
    again = indexer.index_document(doc_id)
    assert again.ok and again.embedded == 0 and again.reused == again.chunks
    assert store.count_for_document(doc_id) == again.chunks  # no duplicates


def test_retrieval_finds_right_document_and_page(env):
    docs, ing, _, retrieval, _ = env
    hr = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    fin = add(docs, "finance.pdf", make_pdf(FINANCE_PAGES))
    ing.process(hr)
    ing.process(fin)
    top = retrieval.search("How many days of annual leave do employees receive?", k=3)
    assert top[0].document_id == hr and top[0].page == 1
    assert "annual leave" in top[0].text and top[0].page_word == "page"
    assert top[0].similarity >= top[-1].similarity
    scoped = retrieval.search("annual leave", k=5, document_ids=[fin])
    assert scoped and {p.document_id for p in scoped} == {fin}
    assert retrieval.search("   ") == []


def test_retrieval_collection_filter(env):
    docs, ing, _, retrieval, _ = env
    col = docs.create_collection("Finance")
    hr = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    fin = add(docs, "finance.pdf", make_pdf(FINANCE_PAGES), collection_id=col)
    ing.process(hr)
    ing.process(fin)
    hits = retrieval.search("annual leave", k=5, collection_id=col)
    assert hits and {p.document_id for p in hits} == {fin}


def test_docx_sections_are_labelled(env):
    docs, ing, _, retrieval, _ = env
    doc_id = add(docs, "policy.docx", make_docx_with_structure())
    ing.process(doc_id)
    hit = retrieval.search("annual leave per year", k=1)[0]
    assert hit.document_id == doc_id and hit.page_word == "section"


def test_delete_removes_vectors_and_prunes_cache(env):
    docs, ing, _, retrieval, store = env
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    ing.process(doc_id)
    docs.delete(doc_id)
    assert store.count_for_document(doc_id) == 0
    assert docs.conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0] == 0
    assert retrieval.search("annual leave") == []


def test_cache_kept_while_another_document_shares_passages(env):
    docs, ing, _, _, _ = env
    a = add(docs, "a.pdf", make_pdf(HR_PAGES))
    b = add(docs, "b.pdf", make_pdf(HR_PAGES, title="Copy with other bytes"))
    ing.process(a)
    ing.process(b)
    docs.delete(a)
    left = docs.conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0]
    assert left == docs.get(b).chunk_count


def test_reprocess_replaces_vectors(env):
    docs, ing, _, _, store = env
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    ing.process(doc_id)
    before = store.count_for_document(doc_id)
    ing.reset_for_reprocess(doc_id)
    assert store.count_for_document(doc_id) == 0
    ing.process(doc_id)
    assert store.count_for_document(doc_id) == before


def test_embedding_failure_marks_document_failed(env):
    docs, ing, indexer, _, _ = env

    class Broken(HashingEmbedder):
        def embed_documents(self, texts):
            raise EmbeddingError("The embedding model could not be loaded.")

    indexer.embedder = Broken()
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    ing.process(doc_id)
    doc = docs.get(doc_id)
    assert doc.status == "failed" and doc.error_code == "EMBEDDING_FAILED"
    assert "could not be loaded" in doc.error_message


def test_stale_model_documents_are_requeued(env):
    docs, ing, indexer, _, _ = env
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    ing.process(doc_id)
    docs.conn.execute("UPDATE documents SET embed_model='old-model' WHERE id=?", (doc_id,))
    docs.conn.commit()
    assert indexer.mark_stale_models() == 1
    assert indexer.pending_ids() == [doc_id]
    assert indexer.index_document(doc_id).ok


def test_interrupted_embedding_resumes(env):
    docs, ing, indexer, _, _ = env
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    ing.process(doc_id)
    docs.conn.execute("UPDATE documents SET status='embedding' WHERE id=?", (doc_id,))
    docs.conn.commit()
    ing.recover_interrupted()
    assert docs.get(doc_id).status == "processed"
    assert indexer.pending_ids() == [doc_id]


def test_worker_processes_and_indexes_in_background():
    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    docs = DocumentService(conn, s)
    doc_id = add(docs, "hr.pdf", make_pdf(HR_PAGES))
    worker = ProcessingWorker(s, HashingEmbedder())
    worker.notify()
    deadline = time.time() + 20
    while time.time() < deadline and docs.get(doc_id).status != "indexed":
        time.sleep(0.2)
    assert docs.get(doc_id).status == "indexed"
    conn.close()
