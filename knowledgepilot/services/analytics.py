"""Workspace statistics computed from stored records only.

Every value returned here is a real count from SQLite. Nothing is estimated.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class WorkspaceStats:
    total_documents: int
    indexed_documents: int
    failed_documents: int
    processed_documents: int
    total_pages: int
    indexed_chunks: int
    questions_asked: int


def workspace_stats(conn: sqlite3.Connection) -> WorkspaceStats:
    doc = conn.execute(
        """
        SELECT COUNT(*)                                        AS total,
               COALESCE(SUM(status = 'indexed'), 0)            AS indexed,
               COALESCE(SUM(status = 'failed'), 0)             AS failed,
               COALESCE(SUM(CASE WHEN status IN ('processed', 'indexed')
                                 THEN page_count END), 0) AS pages,
               COALESCE(SUM(status = 'processed'), 0)          AS processed,
               COALESCE(SUM(CASE WHEN status = 'indexed' THEN chunk_count END), 0) AS chunks
        FROM documents
        """
    ).fetchone()
    questions = conn.execute("SELECT COUNT(*) FROM messages WHERE role = 'user'").fetchone()[0]
    return WorkspaceStats(
        total_documents=int(doc["total"]),
        indexed_documents=int(doc["indexed"]),
        failed_documents=int(doc["failed"]),
        processed_documents=int(doc["processed"]),
        total_pages=int(doc["pages"]),
        indexed_chunks=int(doc["chunks"]),
        questions_asked=int(questions),
    )


# ---------------------------------------------------------------------------
# Usage analytics (Phase 11). All values are read from messages, citations,
# documents and events. ``days=None`` means all time. Dates use the computer's
# local time zone so a day on the chart matches the user's day.
# ---------------------------------------------------------------------------

FLAG_LABELS: dict[str, str] = {
    "below_threshold": "No relevant passages (AI not called)",
    "model_refused": "AI said the documents don't cover it",
    "citations_removed": "Invalid citations removed",
    "no_citations": "Answer had no citations",
}


# Every period filter is the same fixed SQL clause; NULL means "all time".
def _period(days: int | None) -> tuple[str | None, str | None]:
    mod = None if days is None else f"-{int(days)} days"
    return mod, mod


def _percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return int(ordered[index])


@dataclass(frozen=True)
class AnswerStats:
    answers: int
    grounded: int  # answered from the documents (not "not enough information")
    insufficient: int
    cited: int  # grounded answers with at least one verified citation
    median_latency_ms: int | None
    p90_latency_ms: int | None
    latencies_ms: tuple[int, ...]
    flags: dict[str, int]

    @property
    def grounded_rate(self) -> float | None:
        return self.grounded / self.answers if self.answers else None

    @property
    def citation_coverage(self) -> float | None:
        return self.cited / self.grounded if self.grounded else None


def answer_stats(conn: sqlite3.Connection, days: int | None = None) -> AnswerStats:
    rows = conn.execute(
        """
        SELECT m.insufficient, m.latency_ms, m.model, m.flags,
               (SELECT COUNT(*) FROM citations c
                 WHERE c.message_id = m.id AND c.cited = 1) AS cited
        FROM messages m
        WHERE m.role = 'assistant' AND (? IS NULL OR m.created_at >= datetime('now', ?))
        """,
        _period(days),
    ).fetchall()
    flags = dict.fromkeys(FLAG_LABELS, 0)
    latencies: list[int] = []
    grounded = cited = 0
    for r in rows:
        if not r["insufficient"]:
            grounded += 1
            cited += int(r["cited"] > 0)
        if r["model"] and r["latency_ms"] is not None:
            latencies.append(int(r["latency_ms"]))  # only answers that called the AI
        for flag in json.loads(r["flags"]) if r["flags"] else []:
            if flag in flags:
                flags[flag] += 1
    return AnswerStats(
        answers=len(rows),
        grounded=grounded,
        insufficient=len(rows) - grounded,
        cited=cited,
        median_latency_ms=_percentile(latencies, 0.5),
        p90_latency_ms=_percentile(latencies, 0.9),
        latencies_ms=tuple(latencies),
        flags=flags,
    )


@dataclass(frozen=True)
class DayCount:
    day: date
    questions: int
    uploads: int


def daily_activity(
    conn: sqlite3.Connection, days: int = 30, today: date | None = None
) -> list[DayCount]:
    """Questions asked and files uploaded per local day, including days with zero."""
    today = today or date.today()
    start = today - timedelta(days=days - 1)
    questions = dict(
        conn.execute(
            "SELECT date(created_at, 'localtime') d, COUNT(*) FROM messages"
            " WHERE role = 'user' AND date(created_at, 'localtime') >= ? GROUP BY d",
            (start.isoformat(),),
        ).fetchall()
    )
    uploads = dict(
        conn.execute(
            "SELECT date(created_at, 'localtime') d, COUNT(*) FROM events"
            " WHERE type = 'upload' AND date(created_at, 'localtime') >= ? GROUP BY d",
            (start.isoformat(),),
        ).fetchall()
    )
    out = []
    for i in range(days):
        d = start + timedelta(days=i)
        key = d.isoformat()
        out.append(DayCount(d, int(questions.get(key, 0)), int(uploads.get(key, 0))))
    return out


@dataclass(frozen=True)
class DocumentUsage:
    name: str
    answers: int  # answers that cited this document
    passages: int  # cited passages from this document
    deleted: bool


def document_usage(
    conn: sqlite3.Connection, days: int | None = None, limit: int = 10
) -> list[DocumentUsage]:
    rows = conn.execute(
        """
        SELECT COALESCE(d.display_name, MAX(c.label), 'Deleted document') AS name,
               d.id IS NULL AS deleted,
               COUNT(DISTINCT c.message_id) AS answers,
               COUNT(*) AS passages
        FROM citations c
        JOIN messages m ON m.id = c.message_id
        LEFT JOIN documents d ON d.id = c.document_id
        WHERE c.cited = 1 AND (? IS NULL OR m.created_at >= datetime('now', ?))
        GROUP BY c.document_id
        ORDER BY answers DESC, passages DESC, name
        LIMIT ?
        """,
        (*_period(days), limit),
    ).fetchall()
    return [
        DocumentUsage(r["name"], int(r["answers"]), int(r["passages"]), bool(r["deleted"]))
        for r in rows
    ]


def cited_scores(conn: sqlite3.Connection, days: int | None = None) -> list[float]:
    """Similarity scores of passages the AI actually cited."""
    return [
        float(r[0])
        for r in conn.execute(
            "SELECT c.score FROM citations c JOIN messages m ON m.id = c.message_id"
            " WHERE c.cited = 1 AND (? IS NULL OR m.created_at >= datetime('now', ?))",
            _period(days),
        ).fetchall()
    ]


def model_usage(conn: sqlite3.Connection, days: int | None = None) -> list[tuple[str, int]]:
    return [
        (r[0], int(r[1]))
        for r in conn.execute(
            "SELECT model, COUNT(*) n FROM messages WHERE role = 'assistant'"
            " AND model IS NOT NULL AND (? IS NULL OR created_at >= datetime('now', ?))"
            " GROUP BY model ORDER BY n DESC, model",
            _period(days),
        ).fetchall()
    ]


@dataclass(frozen=True)
class ProcessingRow:
    name: str
    file_type: str
    pages: int
    chunks: int
    process_s: float | None
    index_s: float | None


def processing_times(conn: sqlite3.Connection) -> list[ProcessingRow]:
    """Latest successful extraction and indexing time for each current document."""
    rows = conn.execute(
        """
        SELECT d.display_name, d.file_type, COALESCE(d.page_count, 0) AS pages,
               COALESCE(d.chunk_count, 0) AS chunks,
               (SELECT duration_ms FROM events e WHERE e.document_id = d.id
                  AND e.type = 'process_ok' ORDER BY e.id DESC LIMIT 1) AS process_ms,
               (SELECT duration_ms FROM events e WHERE e.document_id = d.id
                  AND e.type = 'index_ok' ORDER BY e.id DESC LIMIT 1) AS index_ms
        FROM documents d
        ORDER BY d.uploaded_at DESC, d.display_name
        """
    ).fetchall()

    def secs(ms):
        return None if ms is None else round(ms / 1000, 1)

    return [
        ProcessingRow(
            r["display_name"],
            r["file_type"],
            int(r["pages"]),
            int(r["chunks"]),
            secs(r["process_ms"]),
            secs(r["index_ms"]),
        )
        for r in rows
    ]


def file_type_counts(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    return [
        (r[0].upper(), int(r[1]))
        for r in conn.execute(
            "SELECT file_type, COUNT(*) n FROM documents GROUP BY file_type ORDER BY n DESC"
        ).fetchall()
    ]
