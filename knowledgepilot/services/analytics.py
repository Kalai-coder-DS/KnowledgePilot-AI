"""Workspace statistics computed from stored records only.

Every value returned here is a real count from SQLite. Nothing is estimated.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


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
