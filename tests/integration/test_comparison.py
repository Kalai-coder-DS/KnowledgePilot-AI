"""Phase 8: comparisons end to end with the offline embedder and mock AI."""

import json

import pytest

from knowledgepilot.adapters.embedder import HashingEmbedder
from knowledgepilot.adapters.llm import LLMError
from knowledgepilot.adapters.llm.mock import MockProvider
from knowledgepilot.adapters.vector_store import ChromaVectorStore
from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.services.comparison import ComparisonService, to_markdown
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.services.ingestion import IngestionService
from knowledgepilot.services.retrieval import RetrievalService
from knowledgepilot.services.text_diff import diff_sentences, document_sentences
from tests.fixtures.factory import make_pdf

V1 = [
    "Employees receive twenty days of annual leave every year.",
    "Remote work is allowed two days per week.",
]
V2 = [
    "Employees receive twenty four days of annual leave every year.",
    "Remote work is allowed three days per week.",
]


class Spy(MockProvider):
    def __init__(self, reply=None):
        self.calls = 0
        self.reply = reply

    def generate(self, system, prompt):
        self.calls += 1
        return self.reply if self.reply is not None else super().generate(system, prompt)


@pytest.fixture
def env():
    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    e = HashingEmbedder()
    store = ChromaVectorStore(s.chroma_dir, e.model_name)
    docs = DocumentService(conn, s, vector_cleanup=store.delete_document)
    ing = IngestionService(conn, s, store.delete_document, IndexingService(conn, e, store))
    ids = []
    for name, pages in (("v1.pdf", V1), ("v2.pdf", V2)):
        doc_id = docs.add_upload(name, make_pdf(pages)).document_id
        assert ing.process(doc_id).ok
        ids.append(doc_id)
    retrieval = RetrievalService(conn, e, store, threshold=0.2)
    yield conn, retrieval, docs, ids, s
    conn.close()


def test_compare_saves_cited_topics_per_document(env):
    conn, retrieval, docs, ids, s = env
    spy = Spy()
    svc = ComparisonService(conn, retrieval, spy, s)
    c = svc.compare(ids, ["annual leave", "remote work"])
    assert spy.calls == 1 and c.id and c.model == "mock-offline"
    leave = c.topics[0]
    assert leave.topic == "annual leave" and leave.covered == {"A": True, "B": True}
    a_marker = int(leave.documents["A"].split("[S")[1].rstrip("]"))
    assert c.source(a_marker).letter == "A" and c.source(a_marker).document_id == ids[0]
    assert c.similarity and 0 < c.similarity[0]["value"] <= 1.0001
    saved = svc.list_saved()
    assert len(saved) == 1 and saved[0].title == "v1.pdf vs v2.pdf"
    again = svc.get(c.id)
    assert again.topics[0].documents == leave.documents and again.sources[0].text
    md = to_markdown(again)
    assert "## annual leave" in md and "**[S1]**" in md
    assert (
        json.loads(
            conn.execute("SELECT document_ids FROM artifacts WHERE id=?", (c.id,)).fetchone()[0]
        )
        == ids
    )


def test_no_relevant_passages_means_no_ai_call(env):
    conn, retrieval, _, ids, s = env
    retrieval.threshold = 0.99
    spy = Spy()
    c = ComparisonService(conn, retrieval, spy, s).compare(ids, ["pets"])
    assert spy.calls == 0 and c.topics[0].status == "not_found" and c.sources == []


def test_unreadable_reply_raises_and_saves_nothing(env):
    conn, retrieval, _, ids, s = env
    svc = ComparisonService(conn, retrieval, Spy("not json at all"), s)
    with pytest.raises(LLMError) as e:
        svc.compare(ids, ["annual leave"])
    assert e.value.code == "BAD_FORMAT" and svc.list_saved() == []


def test_input_validation_and_missing_provider(env):
    conn, retrieval, _, ids, s = env
    svc = ComparisonService(conn, retrieval, None, s)
    with pytest.raises(ValueError):
        svc.compare(ids[:1], ["x"])
    with pytest.raises(ValueError):
        svc.compare([ids[0], ids[0]], ["x"])
    with pytest.raises(LLMError):
        svc.compare(ids, ["annual leave"])
    assert svc.document_similarity(ids)  # works without AI


def test_suggest_topics_and_delete(env):
    conn, retrieval, docs, ids, s = env
    svc = ComparisonService(conn, retrieval, MockProvider(), s)
    topics = svc.suggest_topics(ids)
    assert 1 <= len(topics) <= 6
    c = svc.compare(ids, ["annual leave"])
    docs.delete(ids[1])  # a comparison keeps text from both documents, so it goes too
    assert svc.get(c.id) is None


def test_wording_changes_between_versions(env):
    _, _, docs, ids, _ = env
    a, b = docs.get(ids[0]), docs.get(ids[1])
    d = diff_sentences(
        document_sentences(docs.file_path(a), a.file_type),
        document_sentences(docs.file_path(b), b.file_type),
    )
    assert [(c.kind, c.old_page) for c in d.changes] == [("changed", 1), ("changed", 2)]
    assert "twenty four" in d.changes[0].new
