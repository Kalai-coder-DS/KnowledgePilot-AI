"""Document processing: extract -> clean -> check -> chunk -> store.

Every step writes the document's status and progress to SQLite, so the UI can
show live progress and an interrupted job can be detected and re-run.
Embedding and vector indexing are added in Phase 5.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass

from knowledgepilot.adapters.chunker import SPLITTER_VERSION, chunk_pages
from knowledgepilot.adapters.extractors import ExtractionError, extract
from knowledgepilot.config import Settings
from knowledgepilot.db import transaction
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.utils.cleaning import clean_pages

log = logging.getLogger("knowledgepilot.ingestion")

WORKING_STATUSES = ("extracting", "chunking", "embedding")
MIN_DOCUMENT_CHARS = 50
MIN_PAGE_CHARS = 20


@dataclass(frozen=True)
class ProcessResult:
    document_id: str
    ok: bool
    pages: int = 0
    chunks: int = 0
    error_code: str | None = None
    message: str | None = None
    duration_ms: int = 0


class IngestionService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        settings: Settings,
        vector_cleanup: Callable[[str], None] | None = None,
        indexer: IndexingService | None = None,
    ) -> None:
        self.conn = conn
        self.settings = settings
        self.vector_cleanup = vector_cleanup
        # When set, documents are embedded and indexed right after processing (Phase 5).
        self.indexer = indexer

    # ---------- status helpers ----------

    _SETTABLE = frozenset({"status", "progress", "error_code", "error_message"})

    def _set(self, doc_id: str, **fields) -> None:
        unknown = set(fields) - self._SETTABLE
        if unknown:
            raise ValueError(f"Cannot set {unknown}")
        assignments = ", ".join(f"{k} = ?" for k in fields)
        # Column names come only from the _SETTABLE allowlist above.
        sql = "UPDATE documents SET " + assignments + " WHERE id = ?"  # noqa: S608
        with transaction(self.conn):
            self.conn.execute(sql, (*fields.values(), doc_id))

    def _fail(self, doc_id: str, code: str, message: str, started: float) -> ProcessResult:
        duration = int((time.perf_counter() - started) * 1000)
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE documents SET status='failed', progress=0, error_code=?, error_message=?"
                " WHERE id=?",
                (code, message, doc_id),
            )
            self.conn.execute(
                "INSERT INTO events (type, document_id, duration_ms) VALUES ('process_fail', ?, ?)",
                (doc_id, duration),
            )
        log.warning("processing failed id=%s code=%s", doc_id, code)
        return ProcessResult(doc_id, False, error_code=code, message=message, duration_ms=duration)

    def pending_ids(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT id FROM documents WHERE status = 'uploaded' ORDER BY uploaded_at, rowid"
        ).fetchall()
        return [r["id"] for r in rows]

    def recover_interrupted(self) -> int:
        """Handle documents left mid-processing (e.g. the app was closed).

        Extraction is redone from scratch, so those documents are marked failed with a
        Reprocess hint. Indexing can safely resume, so those go back to 'processed'.
        """
        with transaction(self.conn):
            cur = self.conn.execute(
                "UPDATE documents SET status='failed', progress=0, error_code='INTERRUPTED',"
                " error_message='Processing was interrupted. Use Redo to try again.'"
                " WHERE status IN ('extracting', 'chunking')"
            )
            resumed = self.conn.execute(
                "UPDATE documents SET status='processed', progress=0.7 WHERE status = 'embedding'"
            )
        return cur.rowcount + resumed.rowcount

    def reset_for_reprocess(self, doc_id: str) -> None:
        """Clear a document's derived data and queue it again."""
        if self.vector_cleanup is not None:
            self.vector_cleanup(doc_id)
        with transaction(self.conn):
            self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            self.conn.execute("DELETE FROM pages WHERE document_id = ?", (doc_id,))
            self.conn.execute(
                "UPDATE documents SET status='uploaded', progress=0, error_code=NULL,"
                " error_message=NULL, chunk_count=0, word_count=NULL, processed_at=NULL,"
                " indexed_at=NULL, warnings=NULL WHERE id=?",
                (doc_id,),
            )

    # ---------- the pipeline ----------

    def process(self, doc_id: str) -> ProcessResult:
        started = time.perf_counter()
        row = self.conn.execute(
            "SELECT stored_name, file_type, title, author FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return ProcessResult(
                doc_id, False, error_code="NOT_FOUND", message="Document not found."
            )
        path = self.settings.uploads_dir / row["stored_name"]
        if not path.exists():
            return self._fail(doc_id, "FILE_MISSING", "The stored file is missing.", started)

        # 1. Extract
        self._set(doc_id, status="extracting", progress=0.1, error_code=None, error_message=None)
        try:
            result = extract(path, row["file_type"])
        except ExtractionError as exc:
            return self._fail(doc_id, exc.code, exc.message, started)
        except Exception:
            log.exception("unexpected extraction error id=%s", doc_id)
            return self._fail(
                doc_id,
                "EXTRACTION_FAILED",
                "The text could not be extracted from this file.",
                started,
            )

        if len(result.pages) > self.settings.max_pages:
            return self._fail(
                doc_id,
                "TOO_MANY_PAGES",
                f"This document has {len(result.pages):,} pages. The limit is "
                f"{self.settings.max_pages:,}.",
                started,
            )

        # 2. Clean
        self._set(doc_id, progress=0.4)
        cleaned = clean_pages([p.text for p in result.pages])
        total_chars = sum(len(t) for t in cleaned)

        # 3. Check content
        if total_chars < MIN_DOCUMENT_CHARS:
            if row["file_type"] == "pdf" and result.image_pages > 0:
                return self._fail(
                    doc_id,
                    "NO_TEXT_LAYER",
                    "This looks like a scanned PDF (pages are images). Text recognition (OCR) "
                    "is not supported yet.",
                    started,
                )
            return self._fail(doc_id, "EMPTY_TEXT", "No readable text was found.", started)

        warnings = list(result.warnings)
        if row["file_type"] == "pdf":
            empty = sum(1 for t in cleaned if len(t) < MIN_PAGE_CHARS)
            if empty:
                warnings.append(
                    f"{empty} of {len(cleaned)} pages have little or no text "
                    "(they may be images or blank)."
                )

        # 4. Chunk
        self._set(doc_id, status="chunking", progress=0.6)
        size, overlap = self.settings.chunk_size, self.settings.chunk_overlap
        chunks = chunk_pages(
            [(p.number, text, p.heading) for p, text in zip(result.pages, cleaned, strict=True)],
            size,
            overlap,
        )
        if not chunks:
            return self._fail(doc_id, "EMPTY_TEXT", "No readable text was found.", started)

        # 5. Store pages and chunks atomically
        words = sum(len(re.findall(r"\w+", t)) for t in cleaned)
        config = json.dumps(
            {"chunk_size": size, "chunk_overlap": overlap, "splitter": SPLITTER_VERSION}
        )
        duration = int((time.perf_counter() - started) * 1000)
        with transaction(self.conn):
            self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            self.conn.execute("DELETE FROM pages WHERE document_id = ?", (doc_id,))
            self.conn.executemany(
                "INSERT INTO pages (document_id, page_number, char_count, heading)"
                " VALUES (?, ?, ?, ?)",
                [
                    (doc_id, p.number, len(t), p.heading)
                    for p, t in zip(result.pages, cleaned, strict=True)
                ],
            )
            self.conn.executemany(
                "INSERT INTO chunks (id, document_id, ordinal, page_start, page_end, section,"
                " text, char_count, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        f"{doc_id}:{c.ordinal}",
                        doc_id,
                        c.ordinal,
                        c.page,
                        c.page,
                        c.section,
                        c.text,
                        c.char_count,
                        c.content_hash,
                    )
                    for c in chunks
                ],
            )
            self.conn.execute(
                """UPDATE documents SET status='processed', progress=1, page_count=?,
                   chunk_count=?, word_count=?, chunk_config=?, logical_pages=?,
                   title=COALESCE(title, ?), author=COALESCE(author, ?),
                   created_meta=COALESCE(created_meta, ?), warnings=?,
                   processed_at=datetime('now') WHERE id=?""",
                (
                    len(result.pages),
                    len(chunks),
                    words,
                    config,
                    int(result.logical_pages),
                    result.title,
                    result.author,
                    result.created,
                    json.dumps(warnings) if warnings else None,
                    doc_id,
                ),
            )
            self.conn.execute(
                "INSERT INTO events (type, document_id, duration_ms, value)"
                " VALUES ('process_ok', ?, ?, ?)",
                (doc_id, duration, len(chunks)),
            )
        log.info(
            "processed id=%s pages=%d chunks=%d ms=%d",
            doc_id,
            len(result.pages),
            len(chunks),
            duration,
        )
        if self.indexer is not None:
            self.indexer.index_document(doc_id)
        return ProcessResult(doc_id, True, len(result.pages), len(chunks), duration_ms=duration)

    def process_pending(self) -> list[ProcessResult]:
        return [self.process(doc_id) for doc_id in self.pending_ids()]
