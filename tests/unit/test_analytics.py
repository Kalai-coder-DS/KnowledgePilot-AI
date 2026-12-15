"""Analytics must report exactly what is stored, including empty and edge cases."""

from datetime import date, timedelta

import pytest

from knowledgepilot.db import init_db
from knowledgepilot.services.analytics import (
    answer_stats,
    cited_scores,
    daily_activity,
    document_usage,
    file_type_counts,
    model_usage,
    processing_times,
)


@pytest.fixture
def conn(tmp_path):
    c = init_db(tmp_path / "a.db")
    for doc_id, name, ftype in (("d1", "Policy", "pdf"), ("d2", "Handbook", "docx")):
        c.execute(
            "INSERT INTO documents (id, display_name, stored_name, file_type, size_bytes,"
            " sha256, status, page_count, chunk_count) VALUES (?,?,?,?,1,?,'indexed',4,10)",
            (doc_id, name, doc_id + ".bin", ftype, doc_id),
        )
    c.execute("INSERT INTO conversations (id, title, scope_json) VALUES ('c', 't', '{}')")
    c.commit()
    return c


def add_answer(c, *, insufficient=0, latency=1000, model="m1", flags=None, cites=(), age=0):
    when = f"-{age} days"
    c.execute(
        "INSERT INTO messages (conversation_id, role, content, created_at)"
        " VALUES ('c', 'user', 'q', datetime('now', ?))",
        (when,),
    )
    cur = c.execute(
        "INSERT INTO messages (conversation_id, role, content, insufficient, model,"
        " latency_ms, flags, created_at) VALUES ('c','assistant','a',?,?,?,?,datetime('now', ?))",
        (insufficient, model, latency, flags, when),
    )
    for doc_id, score, cited in cites:
        c.execute(
            "INSERT INTO citations (message_id, marker, document_id, score, cited, label)"
            " VALUES (?, 'S1', ?, ?, ?, 'Old name')",
            (cur.lastrowid, doc_id, score, cited),
        )
    c.commit()


def test_empty_workspace_has_no_made_up_numbers(conn):
    s = answer_stats(conn)
    assert s.answers == 0 and s.grounded_rate is None and s.citation_coverage is None
    assert s.median_latency_ms is None and s.latencies_ms == ()
    assert document_usage(conn) == [] and cited_scores(conn) == [] and model_usage(conn) == []


def test_answer_stats_counts_grounding_citations_and_flags(conn):
    add_answer(conn, latency=1000, cites=[("d1", 0.8, 1), ("d2", 0.5, 0)])
    add_answer(conn, latency=3000, flags='["no_citations"]')
    add_answer(conn, insufficient=1, model=None, latency=40, flags='["below_threshold"]')
    s = answer_stats(conn)
    assert (s.answers, s.grounded, s.insufficient, s.cited) == (3, 2, 1, 1)
    assert s.grounded_rate == pytest.approx(2 / 3)
    assert s.citation_coverage == pytest.approx(0.5)
    # The below-threshold answer never called the AI, so its time is not counted.
    assert s.latencies_ms == (1000, 3000)
    assert s.flags["below_threshold"] == 1 and s.flags["no_citations"] == 1


def test_period_filter_excludes_old_activity(conn):
    add_answer(conn, cites=[("d1", 0.7, 1)], model="old-model", age=40)
    add_answer(conn, cites=[("d2", 0.9, 1)], model="new-model")
    assert answer_stats(conn, 30).answers == 1
    assert answer_stats(conn).answers == 2
    assert [u.name for u in document_usage(conn, 30)] == ["Handbook"]
    assert cited_scores(conn, 30) == [0.9]
    assert model_usage(conn, 30) == [("new-model", 1)]


def test_document_usage_only_counts_cited_passages_and_keeps_deleted(conn):
    add_answer(conn, cites=[("d1", 0.8, 1), ("d1", 0.7, 1), ("d2", 0.6, 0)])
    add_answer(conn, cites=[("gone", 0.6, 1)])
    usage = {u.name: u for u in document_usage(conn)}
    assert usage["Policy"].answers == 1 and usage["Policy"].passages == 2
    assert "Handbook" not in usage
    assert usage["Old name"].deleted


def test_daily_activity_fills_missing_days(conn):
    add_answer(conn)
    conn.execute("INSERT INTO events (type, document_id) VALUES ('upload', 'd1')")
    conn.commit()
    days = daily_activity(conn, 7, today=date.today())
    assert len(days) == 7 and days[-1].day == date.today()
    assert days[0].day == date.today() - timedelta(days=6)
    assert sum(d.questions for d in days) == 1 and sum(d.uploads for d in days) == 1


def test_processing_times_use_latest_events(conn):
    conn.executemany(
        "INSERT INTO events (type, document_id, duration_ms) VALUES (?, 'd1', ?)",
        [("process_ok", 9000), ("process_ok", 4428), ("index_ok", 52637)],
    )
    conn.commit()
    rows = {r.name: r for r in processing_times(conn)}
    assert rows["Policy"].process_s == 4.4 and rows["Policy"].index_s == 52.6
    assert rows["Handbook"].process_s is None
    assert file_type_counts(conn) == [("DOCX", 1), ("PDF", 1)] or file_type_counts(conn) == [
        ("PDF", 1),
        ("DOCX", 1),
    ]
