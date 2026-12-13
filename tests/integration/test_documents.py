import pytest

from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.services.analytics import workspace_stats
from knowledgepilot.services.documents import DocumentService
from tests.fixtures.factory import make_docx, make_pdf


@pytest.fixture
def svc():
    s = get_settings()
    conn = init_db(s.db_path)
    yield DocumentService(conn, s)
    conn.close()


def test_upload_stores_file_and_metadata(svc):
    data = make_pdf(["intro", "methods"], title="Study")
    out = svc.add_upload("study.pdf", data)
    assert out.result == "added"
    doc = svc.get(out.document_id)
    assert doc.status == "uploaded"
    assert doc.page_count == 2 and doc.title == "Study" and doc.label == "Study"
    assert doc.size_bytes == len(data)
    stored = svc.file_path(doc)
    assert stored.read_bytes() == data
    assert stored.name == f"{doc.sha256}.pdf"


def test_stored_name_never_uses_uploaded_filename(svc):
    out = svc.add_upload("../../evil.txt", b"hello")
    doc = svc.get(out.document_id)
    assert doc.display_name == "evil.txt"
    assert svc.file_path(doc).parent == get_settings().uploads_dir


def test_duplicate_content_is_not_added_twice(svc):
    data = make_docx(["same content"])
    first = svc.add_upload("a.docx", data)
    second = svc.add_upload("renamed copy.docx", data)
    assert second.result == "duplicate"
    assert second.document_id == first.document_id
    assert svc.count() == 1


def test_rejected_upload_writes_nothing(svc):
    out = svc.add_upload("fake.pdf", b"not a pdf")
    assert out.result == "rejected" and out.error_code == "TYPE_MISMATCH"
    assert svc.count() == 0
    assert not [p for p in get_settings().uploads_dir.iterdir() if p.is_file()]


def test_library_limit(svc, monkeypatch):
    monkeypatch.setattr(svc.settings, "max_documents", 2)
    assert svc.add_upload("1.txt", b"one").result == "added"
    assert svc.add_upload("2.txt", b"two").result == "added"
    out = svc.add_upload("3.txt", b"three")
    assert out.result == "rejected" and out.error_code == "LIBRARY_FULL"


def test_list_search_filter_and_sort(svc):
    svc.add_upload("alpha.txt", b"a")
    svc.add_upload("beta.pdf", make_pdf(["b"]))
    hr = svc.create_collection("HR policies")
    svc.add_upload("gamma_100%.docx", make_docx(["g"]), collection_id=hr)

    assert [d.display_name for d in svc.list_documents(sort="name")] == [
        "alpha.txt",
        "beta.pdf",
        "gamma_100%.docx",
    ]
    assert [d.display_name for d in svc.list_documents(search="BETA")] == ["beta.pdf"]
    assert [d.display_name for d in svc.list_documents(search="100%")] == ["gamma_100%.docx"]
    assert [d.display_name for d in svc.list_documents(search="%")] == ["gamma_100%.docx"]
    assert svc.list_documents(search="a_p") == []
    assert [d.file_type for d in svc.list_documents(file_types=["txt"])] == ["txt"]
    assert [d.collection_name for d in svc.list_documents(collection_id=hr)] == ["HR policies"]
    assert len(svc.list_documents(statuses=["uploaded"])) == 3
    assert svc.list_documents(statuses=["indexed"]) == []


def test_collections(svc):
    a = svc.create_collection("  Thesis   papers ")
    assert svc.create_collection("Thesis papers") == a
    with pytest.raises(ValueError):
        svc.create_collection("   ")
    out = svc.add_upload("x.txt", b"x", collection_id=a)
    (c,) = svc.list_collections()
    assert (c.name, c.document_count) == ("Thesis papers", 1)
    svc.set_collection(out.document_id, None)
    assert svc.get(out.document_id).collection_id is None


def test_delete_removes_file_rows_and_calls_vector_cleanup(svc):
    cleaned = []
    svc.vector_cleanup = cleaned.append
    out = svc.add_upload("doc.pdf", make_pdf(["page"]))
    doc = svc.get(out.document_id)
    svc.conn.execute(
        "INSERT INTO chunks (id, document_id, ordinal, page_start, page_end, text, char_count,"
        " content_hash) VALUES (?, ?, 0, 1, 1, 'page', 4, 'h')",
        (f"{doc.id}:0", doc.id),
    )
    svc.conn.execute(
        "INSERT INTO artifacts (kind, document_ids, content) VALUES ('summary', ?, 's')",
        (f'["{doc.id}"]',),
    )
    svc.conn.commit()

    assert svc.delete(doc.id) is True
    assert cleaned == [doc.id]
    assert svc.get(doc.id) is None
    assert not svc.file_path(doc).exists()
    assert svc.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert svc.conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == 0
    assert svc.delete(doc.id) is False


def test_deleted_file_can_be_uploaded_again(svc):
    data = b"come back"
    first = svc.add_upload("a.txt", data)
    svc.delete(first.document_id)
    assert svc.add_upload("a.txt", data).result == "added"


def test_previews(svc):
    pdf = svc.get(svc.add_upload("p.pdf", make_pdf(["first page text", "second"])).document_id)
    assert svc.preview_pdf_page(pdf, 2).startswith(b"\x89PNG")
    assert "first page text" in svc.preview_text(pdf)
    d = svc.get(svc.add_upload("d.docx", make_docx(["Hello Word"])).document_id)
    assert "Hello Word" in svc.preview_text(d)
    t = svc.get(svc.add_upload("t.txt", "Grüße".encode("cp1252")).document_id)
    assert "Grüße" in svc.preview_text(t)


def test_events_are_counts_only(svc):
    svc.add_upload("ok.txt", b"confidential words")
    svc.add_upload("bad.pdf", b"nope")
    rows = svc.conn.execute("SELECT type FROM events ORDER BY id").fetchall()
    assert [r["type"] for r in rows] == ["upload", "upload_rejected"]
    stats = workspace_stats(svc.conn)
    assert stats.total_documents == 1
