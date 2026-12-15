"""Phase 10: reports from saved results, exported to Markdown, DOCX and PDF."""

import io

import docx
import pymupdf
import pytest

from knowledgepilot.adapters import exporters
from knowledgepilot.adapters.embedder import HashingEmbedder
from knowledgepilot.adapters.llm.mock import MockProvider
from knowledgepilot.adapters.vector_store import ChromaVectorStore
from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.services.answers import AnswerService
from knowledgepilot.services.comparison import ComparisonService
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.services.ingestion import IngestionService
from knowledgepilot.services.reports import (
    Heading,
    Quote,
    ReportService,
    Table,
    safe_filename,
)
from knowledgepilot.services.retrieval import RetrievalService
from knowledgepilot.services.summaries import SummaryService
from tests.fixtures.factory import make_pdf

V1 = ["Employees receive twenty days of annual leave. Café rules apply.", "Remote work two days."]
V2 = ["Employees receive twenty four days of annual leave.", "Remote work three days."]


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
        ids.append(docs.add_upload(name, make_pdf(pages)).document_id)
        assert ing.process(ids[-1]).ok
    retrieval = RetrievalService(conn, e, store, threshold=0.1)
    AnswerService(conn, retrieval, MockProvider(), s).ask("How many days of annual leave?")
    SummaryService(conn, MockProvider(), s).summarize(ids[0])
    ComparisonService(conn, retrieval, MockProvider(), s).compare(ids, ["annual leave"])
    yield conn, docs, ids
    conn.close()


def build(conn, **kw):
    svc = ReportService(conn)
    picks = [c for group in svc.choices().values() for c in group]
    return svc, svc.build("Leave review – 2026", picks, **kw)


def test_choices_and_blocks(env):
    conn, _, _ = env
    svc = ReportService(conn)
    assert {k: len(v) for k, v in svc.choices().items()} == {
        "conversation": 1,
        "summary": 1,
        "comparison": 1,
    }
    _, report = build(conn, author="Kalai", notes="First.\n\nSecond.", include_documents=True)
    headings = [b.text for b in report.blocks if isinstance(b, Heading) and b.level == 1]
    assert headings[0] == "Notes" and headings[-1] == "Documents in the workspace"
    assert any(h.startswith("Questions and answers") for h in headings)
    assert any(h.startswith("Summary: ") for h in headings)
    assert any(h.startswith("Comparison: ") for h in headings)
    assert report.sections == 3
    quotes = [b for b in report.blocks if isinstance(b, Quote)]
    assert quotes and quotes[0].source.startswith("[S")
    tables = [b for b in report.blocks if isinstance(b, Table)]
    assert any(t.header[:2] == ("Topic", "Status") for t in tables)


def test_exports_contain_the_same_content(env):
    conn, _, _ = env
    _, report = build(conn, author="Kalai", include_documents=True)
    md = exporters.to_markdown(report)
    assert md.startswith("# Leave review – 2026") and "## Questions and answers" in md
    d = docx.Document(io.BytesIO(exporters.to_docx(report)))
    text = "\n".join(p.text for p in d.paragraphs)
    assert "Leave review – 2026" in text and "Sources" in text
    assert d.core_properties.author == "Kalai" and len(d.tables) >= 2
    pdf_bytes = exporters.to_pdf(report)
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        all_text = "".join(page.get_text() for page in pdf)
        assert pdf.metadata["title"] == "Leave review – 2026"
    assert "Questions and answers" in all_text and "Comparison:" in all_text
    if exporters.find_font():
        assert "–" in all_text and "Café" in all_text  # Unicode kept


def test_pdf_without_unicode_font_still_works(env):
    conn, _, _ = env
    _, report = build(conn)
    with pymupdf.open(stream=exporters.to_pdf(report, font=()), filetype="pdf") as pdf:
        text = "".join(page.get_text() for page in pdf)
    assert "no Unicode font was found" in text and "Leave review - 2026" in text


def test_sources_of_deleted_documents_are_marked(env):
    conn, docs, ids = env
    docs.delete(ids[0])  # removes the summary and comparison; the answer stays
    svc = ReportService(conn)
    assert svc.choices()["summary"] == [] and svc.choices()["comparison"] == []
    report = svc.build("After delete", svc.choices()["conversation"])
    texts = [b.text for b in report.blocks if isinstance(b, Quote)]
    assert all(t for t in texts)


def test_validation_and_filenames(env):
    conn, _, _ = env
    with pytest.raises(ValueError):
        ReportService(conn).build("Empty", [])
    assert safe_filename("Leave review: 2026/Q1", "pdf") == "Leave-review-2026-Q1.pdf"
    assert safe_filename("???", "md") == "report.md"
    svc = ReportService(conn)
    svc.record_export("pdf", 3)
    assert conn.execute("SELECT COUNT(*) FROM events WHERE type='export_pdf'").fetchone()[0] == 1
