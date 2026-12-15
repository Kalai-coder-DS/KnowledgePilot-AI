import sqlite3

import pytest

from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db, migrate
from knowledgepilot.services.analytics import workspace_stats

EXPECTED_TABLES = {
    "collections",
    "documents",
    "pages",
    "chunks",
    "conversations",
    "messages",
    "citations",
    "artifacts",
    "events",
    "settings",
    "schema_version",
}


@pytest.fixture
def conn():
    c = init_db(get_settings().db_path)
    yield c
    c.close()


def test_schema_created(conn):
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert EXPECTED_TABLES <= names


def test_migrations_are_idempotent(conn):
    assert migrate(conn) == migrate(conn) == 4


def test_foreign_keys_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO chunks (id, document_id, ordinal, page_start, page_end, text,"
            " char_count, content_hash) VALUES ('x:0', 'missing', 0, 1, 1, 't', 1, 'h')"
        )


def test_invalid_status_rejected(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO documents (id, display_name, stored_name, file_type, size_bytes,"
            " sha256, status) VALUES ('d1', 'a.pdf', 'h.pdf', 'pdf', 1, 'h', 'bogus')"
        )


def test_empty_workspace_stats_are_zero(conn):
    s = workspace_stats(conn)
    assert (s.total_documents, s.indexed_chunks, s.total_pages, s.questions_asked) == (0, 0, 0, 0)


def test_stats_count_only_real_rows(conn):
    conn.execute(
        "INSERT INTO documents (id, display_name, stored_name, file_type, size_bytes, sha256,"
        " status, page_count, chunk_count) VALUES"
        " ('d1','a.pdf','h1.pdf','pdf',10,'h1','indexed',12,40),"
        " ('d2','b.pdf','h2.pdf','pdf',10,'h2','failed',NULL,0)"
    )
    s = workspace_stats(conn)
    assert s.total_documents == 2
    assert s.indexed_documents == 1
    assert s.failed_documents == 1
    assert s.total_pages == 12
    assert s.indexed_chunks == 40


def test_deleting_document_cascades(conn):
    conn.execute(
        "INSERT INTO documents (id, display_name, stored_name, file_type, size_bytes, sha256,"
        " status) VALUES ('d1','a.pdf','h1.pdf','pdf',10,'h1','indexed')"
    )
    conn.execute(
        "INSERT INTO chunks (id, document_id, ordinal, page_start, page_end, text, char_count,"
        " content_hash) VALUES ('d1:0','d1',0,1,1,'text',4,'c')"
    )
    conn.execute("DELETE FROM documents WHERE id='d1'")
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0


def test_preferences_round_trip(tmp_path):
    from knowledgepilot.db import get_pref, init_db, set_pref

    conn = init_db(tmp_path / "p.db")
    assert get_pref(conn, "theme", "dark") == "dark"
    set_pref(conn, "theme", "light")
    set_pref(conn, "theme", "light")  # updating the same key twice is fine
    assert get_pref(conn, "theme", "dark") == "light"
