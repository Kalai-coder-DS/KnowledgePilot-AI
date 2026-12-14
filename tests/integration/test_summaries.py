"""Phase 9: summaries end to end with the mock AI."""

import json

import pytest

from knowledgepilot.adapters.llm import LLMError
from knowledgepilot.adapters.llm.mock import MockProvider
from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.services import summaries as sm
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.ingestion import IngestionService
from tests.fixtures.factory import make_docx_with_structure, make_pdf

PAGES = [
    "Employees receive twenty four days of annual leave every calendar year.",
    "Sick leave requires a medical certificate after three days of absence.",
    "Expense claims must be submitted within forty five days with receipts.",
]


class Spy(MockProvider):
    def __init__(self, reply=None):
        self.prompts = []
        self.reply = reply

    def generate(self, system, prompt):
        self.prompts.append(prompt)
        return self.reply if self.reply is not None else super().generate(system, prompt)


@pytest.fixture
def env():
    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    docs = DocumentService(conn, s)
    ing = IngestionService(conn, s)
    doc_id = docs.add_upload("policy.pdf", make_pdf(PAGES)).document_id
    assert ing.process(doc_id).ok  # processed is enough: summaries need no embeddings
    yield conn, docs, ing, doc_id, s
    conn.close()


def test_summary_has_page_cited_items_and_is_saved(env):
    conn, _, _, doc_id, s = env
    spy = Spy()
    svc = sm.SummaryService(conn, spy, s)
    out = svc.summarize(doc_id, "short")
    assert len(spy.prompts) == 1 and "[p1]" in spy.prompts[0] and "[p3]" in spy.prompts[0]
    assert out.summary and out.key_points and out.flags == []
    assert out.cited_pages() == [1, 2, 3] and out.page_word == "page"
    assert svc.cached(doc_id, "short", 1, 3).id == out.id
    assert svc.cached(doc_id, "medium", 1, 3) is None
    assert [x.id for x in svc.list_saved()] == [out.id]
    assert svc.get(out.id).key_points == out.key_points


def test_page_range_and_focus_are_sent(env):
    conn, _, _, doc_id, s = env
    spy = Spy()
    out = sm.SummaryService(conn, spy, s).summarize(doc_id, "detailed", 2, 3, focus="deadlines")
    assert "[p1]" not in spy.prompts[0] and "Focus on: deadlines" in spy.prompts[0]
    assert out.first_page == 2 and set(out.cited_pages()) <= {2, 3}


def test_long_documents_are_summarised_in_parts(env, monkeypatch):
    conn, _, _, doc_id, s = env
    monkeypatch.setattr(sm, "split_parts", lambda pages: [dict([kv]) for kv in pages.items()])
    spy = Spy()
    steps = []
    out = sm.SummaryService(conn, spy, s).summarize(
        doc_id, progress=lambda i, n: steps.append((i, n))
    )
    assert len(spy.prompts) == 4 and "Partial summaries" in spy.prompts[-1]
    assert out.parts == 3 and steps[-1] == (4, 4)
    assert out.cited_pages() == [1, 2, 3]


def test_invented_pages_are_removed_and_flagged(env):
    conn, _, _, doc_id, s = env
    reply = json.dumps(
        {
            "summary": [{"text": "Leave is 24 days.", "pages": [1, 42]}],
            "key_points": [{"text": "Claims in 45 days", "pages": []}],
            "topics": [],
            "key_terms": [],
        }
    )
    out = sm.SummaryService(conn, Spy(reply), s).summarize(doc_id)
    assert out.summary[0].pages == [1]
    assert out.flags == ["pages_removed", "uncited_items"]


def test_errors_and_validation(env):
    conn, _, _, doc_id, s = env
    with pytest.raises(LLMError) as e:
        sm.SummaryService(conn, Spy("not json"), s).summarize(doc_id)
    assert e.value.code == "BAD_FORMAT"
    with pytest.raises(LLMError):
        sm.SummaryService(conn, None, s).summarize(doc_id)
    with pytest.raises(ValueError):
        sm.SummaryService(conn, Spy(), s).summarize(doc_id, first=3, last=2)
    with pytest.raises(ValueError):
        sm.SummaryService(conn, Spy(), s).summarize(doc_id, length="huge")
    assert sm.SummaryService(conn, Spy(), s).list_saved() == []


def test_docx_uses_sections_and_delete_removes_summary(env):
    conn, docs, ing, _, s = env
    doc_id = docs.add_upload("policy.docx", make_docx_with_structure()).document_id
    ing.process(doc_id)
    svc = sm.SummaryService(conn, Spy(), s)
    out = svc.summarize(doc_id)
    assert out.page_word == "section"
    docs.delete(doc_id)
    assert svc.get(out.id) is None


def test_reprocessing_invalidates_the_cache(env):
    conn, _, ing, doc_id, s = env
    svc = sm.SummaryService(conn, Spy(), s)
    svc.summarize(doc_id)
    ing.reset_for_reprocess(doc_id)
    ing.process(doc_id)
    conn.execute("UPDATE documents SET processed_at = '2099-01-01' WHERE id = ?", (doc_id,))
    conn.commit()
    assert svc.cached(doc_id, "medium", 1, 3) is None
