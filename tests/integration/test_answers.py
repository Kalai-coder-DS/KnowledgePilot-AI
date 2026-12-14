"""Phase 7: the answer pipeline end to end with offline providers."""

import pytest

from knowledgepilot.adapters.embedder import HashingEmbedder
from knowledgepilot.adapters.llm import LLMError
from knowledgepilot.adapters.llm.mock import MockProvider
from knowledgepilot.adapters.vector_store import ChromaVectorStore
from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.services.answers import AnswerService
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.services.ingestion import IngestionService
from knowledgepilot.services.prompts import INSUFFICIENT_PHRASE, REWRITE_MARKER
from knowledgepilot.services.retrieval import RetrievalService
from tests.fixtures.factory import make_pdf

PAGES = [
    "Employees receive twenty four days of annual leave every calendar year.",
    "Sick leave requires a medical certificate after three days of absence.",
    "Expense claims must be submitted within forty five days with receipts.",
]


class Scripted:
    """Returns fixed replies and records every call."""

    name = "scripted"
    model = "scripted-1"

    def __init__(self, reply="Answer:\nTwenty four days [S1].\n\nInterpretation:\nNone"):
        self.reply = reply
        self.calls = []

    def generate(self, system, prompt):
        self.calls.append(prompt)
        if REWRITE_MARKER in prompt:
            return "How many days of sick leave certificate rules apply?"
        return self.reply

    def stream(self, system, prompt):
        self.calls.append(prompt)
        yield from (self.reply[:10], self.reply[10:])


@pytest.fixture
def env():
    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    e = HashingEmbedder()
    store = ChromaVectorStore(s.chroma_dir, e.model_name)
    docs = DocumentService(conn, s, vector_cleanup=store.delete_document)
    ing = IngestionService(conn, s, store.delete_document, IndexingService(conn, e, store))
    doc_id = docs.add_upload("policy.pdf", make_pdf(PAGES)).document_id
    assert ing.process(doc_id).ok
    retrieval = RetrievalService(conn, e, store, threshold=0.2, top_k=3)
    yield conn, retrieval, docs, doc_id, s
    conn.close()


def test_answer_is_saved_with_verified_citations(env):
    conn, retrieval, _, doc_id, s = env
    provider = Scripted()
    svc = AnswerService(conn, retrieval, provider, s)
    conv, msg = svc.ask("How many days of annual leave?")
    assert msg.content == "Twenty four days [S1]." and msg.interpretation is None
    assert not msg.insufficient and msg.flags == ()
    assert [c.marker for c in msg.cited_sources] == [1]
    s1 = msg.cited_sources[0]
    assert s1.document_id == doc_id and s1.page == 1 and "annual leave" in s1.text
    assert len(msg.citations) == 3  # every passage sent is recorded; only S1 is cited
    history = svc.messages(conv)
    assert [m.role for m in history] == ["user", "assistant"]
    assert svc.list_conversations()[0].title == "How many days of annual leave?"
    assert "<sources>" in provider.calls[0] and "[S1]" in provider.calls[0]


def test_below_threshold_makes_no_ai_call(env):
    conn, retrieval, _, _, s = env
    provider = Scripted()
    retrieval.threshold = 0.99
    _, msg = AnswerService(conn, retrieval, provider, s).ask("What is the dress code?")
    assert msg.insufficient and msg.content == INSUFFICIENT_PHRASE
    assert msg.flags == ("below_threshold",) and provider.calls == []
    assert msg.citations and not msg.cited_sources  # closest passages kept, not cited


def test_invented_citations_are_removed_and_flagged(env):
    conn, retrieval, _, _, s = env
    provider = Scripted("Answer:\nTwenty four days [S1][S9]. Also free lunch [S12].")
    _, msg = AnswerService(conn, retrieval, provider, s).ask("annual leave days")
    assert "[S9]" not in msg.content and "[S12]" not in msg.content
    assert "citations_removed" in msg.flags


def test_uncited_answer_and_model_refusal_are_flagged(env):
    conn, retrieval, _, _, s = env
    _, uncited = AnswerService(conn, retrieval, Scripted("Answer:\nTwenty four."), s).ask(
        "annual leave days"
    )
    assert "no_citations" in uncited.flags
    refusal = Scripted(f"Answer:\n{INSUFFICIENT_PHRASE}")
    _, msg = AnswerService(conn, retrieval, refusal, s).ask("annual leave days")
    assert msg.insufficient and msg.flags == ("model_refused",) and not msg.cited_sources


def test_follow_up_is_rewritten_with_history(env):
    conn, retrieval, _, _, s = env
    provider = Scripted()
    svc = AnswerService(conn, retrieval, provider, s)
    conv, _ = svc.ask("How many days of annual leave?")
    _, follow = svc.ask("and what about sick days?", conversation_id=conv)
    rewrite_prompt = next(c for c in provider.calls if REWRITE_MARKER in c)
    assert "User: How many days of annual leave?" in rewrite_prompt
    assert follow.rewritten_query.startswith("How many days of sick leave")
    assert len(svc.messages(conv)) == 4 and len(svc.list_conversations()) == 1


def test_streaming_path_and_context_cap(env, monkeypatch):
    conn, retrieval, _, _, s = env
    monkeypatch.setattr(s, "max_context_chars", 2000)
    svc = AnswerService(conn, retrieval, Scripted(), s)
    prepared = svc.prepare("annual leave days")
    assert prepared.needs_model and sum(len(p.text) for p in prepared.context) <= 2000
    raw = "".join(svc.stream(prepared))
    _, msg = svc.finalize(prepared, raw)
    assert msg.content == "Twenty four days [S1]."


def test_provider_failure_saves_nothing(env):
    conn, retrieval, _, _, s = env

    class Failing(Scripted):
        def generate(self, system, prompt):
            raise LLMError("QUOTA", "Rate limit reached.")

    svc = AnswerService(conn, retrieval, Failing(), s)
    with pytest.raises(LLMError):
        svc.ask("annual leave days")
    assert svc.list_conversations() == []


def test_deleting_documents_and_conversations(env):
    conn, retrieval, docs, doc_id, s = env
    svc = AnswerService(conn, retrieval, MockProvider(), s)
    conv, msg = svc.ask("annual leave days")
    assert msg.cited_sources
    docs.delete(doc_id)
    kept = svc.messages(conv)[1]
    assert kept.cited_sources[0].text is None  # source gone, label kept
    assert kept.cited_sources[0].label == "policy.pdf"
    svc.delete_conversation(conv)
    assert svc.messages(conv) == []
    assert conn.execute("SELECT COUNT(*) FROM citations").fetchone()[0] == 0
