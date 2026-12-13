import json
import sqlite3
import time

import pytest

from knowledgepilot.config import get_settings
from knowledgepilot.db import connect, init_db
from knowledgepilot.services.documents import DocumentService
from knowledgepilot.services.ingestion import IngestionService
from knowledgepilot.services.worker import ProcessingWorker
from tests.fixtures.factory import (
    make_blank_pdf,
    make_docx_with_structure,
    make_long_pdf,
    make_pdf,
    make_scanned_pdf,
)


@pytest.fixture
def env():
    s = get_settings()
    conn = init_db(s.db_path)
    yield DocumentService(conn, s), IngestionService(conn, s)
    conn.close()


def add(docs, name, data):
    out = docs.add_upload(name, data)
    assert out.result == "added", out.message
    return out.document_id


def test_pdf_processed_with_exact_pages(env):
    docs, ing = env
    doc_id = add(docs, "report.pdf", make_long_pdf(6))
    res = ing.process(doc_id)
    assert res.ok and res.pages == 6
    doc = docs.get(doc_id)
    assert doc.status == "processed" and doc.progress == 1
    assert doc.page_count == 6 and doc.chunk_count == res.chunks
    assert not doc.logical_pages and doc.page_word == "page"
    chunks = docs.list_chunks(doc_id)
    assert {c.page for c in chunks} == set(range(1, 7))
    for c in chunks:
        assert f"region {c.page} " in c.text or f"Section {c.page}." in c.text
        assert "ACME Corp Annual Report" not in c.text  # header removed
        assert "of 6" not in c.text  # footer removed
    assert json.loads(
        docs.conn.execute("SELECT chunk_config FROM documents WHERE id=?", (doc_id,)).fetchone()[0]
    ) == {"chunk_size": 800, "chunk_overlap": 150, "splitter": "recursive-v1"}


def test_chunk_size_setting_is_used(env, monkeypatch):
    docs, ing = env
    monkeypatch.setattr(ing.settings, "chunk_size", 300)
    monkeypatch.setattr(ing.settings, "chunk_overlap", 50)
    doc_id = add(docs, "r.pdf", make_long_pdf(2))
    ing.process(doc_id)
    assert all(len(c.text) <= 300 for c in docs.list_chunks(doc_id))


def test_docx_sections_headings_and_tables(env):
    docs, ing = env
    doc_id = add(docs, "policy.docx", make_docx_with_structure())
    assert ing.process(doc_id).ok
    doc = docs.get(doc_id)
    assert doc.logical_pages and doc.page_word == "section"
    text = " ".join(c.text for c in docs.list_chunks(doc_id))
    assert "20 days of annual leave" in text
    assert "Years of service | Extra days" in text
    assert docs.list_chunks(doc_id)[0].section == "Leave Policy"


def test_txt_windows_encoding(env):
    docs, ing = env
    body = ("Café policy: résumé reviews happen in Q3.\n\n" * 30).encode("cp1252")
    doc_id = add(docs, "notes.txt", body)
    assert ing.process(doc_id).ok
    assert "Café policy: résumé" in docs.list_chunks(doc_id)[0].text


def test_scanned_pdf_reports_no_text_layer(env):
    docs, ing = env
    doc_id = add(docs, "scan.pdf", make_scanned_pdf())
    res = ing.process(doc_id)
    assert not res.ok and res.error_code == "NO_TEXT_LAYER"
    doc = docs.get(doc_id)
    assert doc.status == "failed" and "scanned" in doc.error_message
    assert docs.list_chunks(doc_id) == []


def test_blank_pdf_reports_empty_text(env):
    docs, ing = env
    doc_id = add(docs, "blank.pdf", make_blank_pdf())
    assert ing.process(doc_id).error_code == "EMPTY_TEXT"


def test_partly_empty_pdf_warns(env):
    import pymupdf

    full = pymupdf.open(stream=make_long_pdf(3), filetype="pdf")
    full.new_page()  # blank last page
    doc_id = add(docs := env[0], "mixed.pdf", full.tobytes())
    assert env[1].process(doc_id).ok
    assert any("little or no text" in w for w in docs.get(doc_id).warnings)


def test_missing_file_fails_cleanly(env):
    docs, ing = env
    doc_id = add(docs, "a.pdf", make_pdf(["hello world " * 20]))
    docs.file_path(docs.get(doc_id)).unlink()
    assert ing.process(doc_id).error_code == "FILE_MISSING"


def test_events_record_counts_not_text(env):
    docs, ing = env
    doc_id = add(docs, "a.pdf", make_pdf(["Confidential salary data " * 20]))
    ing.process(doc_id)
    row = docs.conn.execute("SELECT * FROM events WHERE type='process_ok'").fetchone()
    assert row["document_id"] == doc_id and row["value"] >= 1
    dump = " ".join(str(tuple(r)) for r in docs.conn.execute("SELECT * FROM events"))
    assert "salary" not in dump


def test_reprocess_resets_and_rebuilds(env, monkeypatch):
    docs, ing = env
    doc_id = add(docs, "r.pdf", make_long_pdf(3))
    ing.process(doc_id)
    first = docs.get(doc_id).chunk_count
    cleaned = []
    ing.vector_cleanup = cleaned.append
    ing.reset_for_reprocess(doc_id)
    assert cleaned == [doc_id]
    doc = docs.get(doc_id)
    assert doc.status == "uploaded" and doc.chunk_count == 0
    assert ing.pending_ids() == [doc_id]
    monkeypatch.setattr(ing.settings, "chunk_size", 200)
    monkeypatch.setattr(ing.settings, "chunk_overlap", 50)
    ing.process(doc_id)
    assert docs.get(doc_id).chunk_count > first


def test_interrupted_documents_are_recovered(env):
    docs, ing = env
    a = add(docs, "a.txt", b"some text " * 20)
    docs.conn.execute("UPDATE documents SET status='extracting' WHERE id=?", (a,))
    docs.conn.commit()
    assert ing.recover_interrupted() == 1
    doc = docs.get(a)
    assert doc.status == "failed" and doc.error_code == "INTERRUPTED"


def test_delete_removes_pages_and_chunks(env):
    docs, ing = env
    doc_id = add(docs, "r.pdf", make_long_pdf(2))
    ing.process(doc_id)
    docs.delete(doc_id)
    for table in ("pages", "chunks"):
        assert docs.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_process_pending_handles_good_and_bad(env):
    docs, ing = env
    add(docs, "good.pdf", make_pdf(["Useful content here. " * 10]))
    add(docs, "scan.pdf", make_scanned_pdf())
    results = ing.process_pending()
    assert sorted(r.ok for r in results) == [False, True]
    assert ing.pending_ids() == []


def test_background_worker_processes_queue(env):
    docs, _ = env
    doc_id = add(docs, "w.pdf", make_long_pdf(2))
    worker = ProcessingWorker(get_settings())
    worker.notify()
    deadline = time.time() + 20
    while time.time() < deadline and docs.get(doc_id).status != "processed":
        time.sleep(0.2)
    assert docs.get(doc_id).status == "processed"


def test_upgrade_from_phase3_database_keeps_documents(tmp_path):
    """A Phase 3 database (schema v1) upgrades to v2 without losing documents."""
    from importlib import resources

    db_path = tmp_path / "old.db"
    conn = connect(db_path)
    v1 = resources.files("knowledgepilot.migrations").joinpath("001_initial.sql").read_text()
    conn.executescript(v1)
    conn.execute(
        "CREATE TABLE schema_version (version INTEGER PRIMARY KEY, name TEXT NOT NULL,"
        " applied_at TEXT NOT NULL DEFAULT (datetime('now')))"
    )
    conn.execute("INSERT INTO schema_version (version, name) VALUES (1, '001_initial.sql')")
    conn.execute(
        "INSERT INTO documents (id, display_name, stored_name, file_type, size_bytes,"
        " sha256, status) VALUES ('d1','a.pdf','h.pdf','pdf',1,'h','uploaded')"
    )
    conn.commit()
    conn.close()

    conn = init_db(db_path)
    assert conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 2
    assert conn.execute("SELECT status FROM documents WHERE id='d1'").fetchone()[0] == "uploaded"
    conn.execute("UPDATE documents SET status='processed' WHERE id='d1'")  # new status allowed
    with pytest.raises(sqlite3.IntegrityError):  # foreign keys still enforced
        conn.execute(
            "INSERT INTO pages (document_id, page_number, char_count) VALUES ('missing', 1, 1)"
        )
