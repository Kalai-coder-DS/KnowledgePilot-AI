"""Document management: accept uploads, store metadata, list, preview and delete."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf

from knowledgepilot.config import Settings
from knowledgepilot.db import transaction
from knowledgepilot.services.indexing import prune_embedding_cache
from knowledgepilot.utils.hashing import sha256_bytes
from knowledgepilot.utils.validation import decode_text, sanitize_display_name, validate_upload

log = logging.getLogger("knowledgepilot.documents")

STATUSES = ("uploaded", "extracting", "chunking", "embedding", "indexed", "failed")


@dataclass(frozen=True)
class Document:
    id: str
    display_name: str
    stored_name: str
    file_type: str
    size_bytes: int
    sha256: str
    status: str
    progress: float
    error_code: str | None
    error_message: str | None
    page_count: int | None
    chunk_count: int
    title: str | None
    author: str | None
    collection_id: int | None
    collection_name: str | None
    uploaded_at: str
    indexed_at: str | None
    processed_at: str | None = None
    word_count: int | None = None
    logical_pages: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return self.title or self.display_name

    @property
    def page_word(self) -> str:
        """DOCX and TXT have no printed pages, so their units are called sections."""
        return "section" if self.logical_pages else "page"


@dataclass(frozen=True)
class StoredChunk:
    id: str
    ordinal: int
    page: int
    section: str | None
    text: str


@dataclass(frozen=True)
class UploadOutcome:
    name: str
    result: Literal["added", "duplicate", "rejected"]
    message: str
    document_id: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class Collection:
    id: int
    name: str
    document_count: int


VectorCleanup = Callable[[str], None]


class DocumentService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        settings: Settings,
        vector_cleanup: VectorCleanup | None = None,
    ) -> None:
        self.conn = conn
        self.settings = settings
        # Phase 5 plugs in the vector store here so deletes also remove vectors.
        self.vector_cleanup = vector_cleanup
        settings.ensure_dirs()

    # ---------- uploads ----------

    def add_upload(self, name: str, data: bytes, collection_id: int | None = None) -> UploadOutcome:
        display = sanitize_display_name(name)
        result = validate_upload(
            display, data, self.settings.max_file_bytes, self.settings.max_pages
        )
        if not result.ok:
            self._event("upload_rejected")
            return UploadOutcome(display, "rejected", result.message or "", None, result.error_code)

        digest = sha256_bytes(data)
        existing = self.conn.execute(
            "SELECT id, display_name FROM documents WHERE sha256 = ?", (digest,)
        ).fetchone()
        if existing:
            return UploadOutcome(
                display,
                "duplicate",
                f'Already in your library as "{existing["display_name"]}". Not added again.',
                existing["id"],
                "DUPLICATE",
            )

        if self.count() >= self.settings.max_documents:
            return UploadOutcome(
                display,
                "rejected",
                f"Your library has reached its limit of {self.settings.max_documents} documents.",
                None,
                "LIBRARY_FULL",
            )

        stored_name = f"{digest}.{result.file_type}"
        self._write_atomic(self.settings.uploads_dir / stored_name, data)
        doc_id = str(uuid.uuid4())
        try:
            with transaction(self.conn):
                self.conn.execute(
                    """INSERT INTO documents (id, collection_id, display_name, stored_name,
                       file_type, size_bytes, sha256, status, page_count, title, author)
                       VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?, ?)""",
                    (
                        doc_id,
                        collection_id,
                        display,
                        stored_name,
                        result.file_type,
                        len(data),
                        digest,
                        result.page_count,
                        result.title,
                        result.author,
                    ),
                )
                self.conn.execute(
                    "INSERT INTO events (type, document_id, value) VALUES ('upload', ?, ?)",
                    (doc_id, len(data)),
                )
        except Exception:
            (self.settings.uploads_dir / stored_name).unlink(missing_ok=True)
            raise
        log.info("document added id=%s type=%s bytes=%d", doc_id, result.file_type, len(data))
        return UploadOutcome(display, "added", "Added to your library.", doc_id)

    @staticmethod
    def _write_atomic(path: Path, data: bytes) -> None:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".upload-", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise

    # ---------- queries ----------

    _SELECT = """SELECT d.*, c.name AS collection_name FROM documents d
                 LEFT JOIN collections c ON c.id = d.collection_id"""

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> Document:
        return Document(
            id=row["id"],
            display_name=row["display_name"],
            stored_name=row["stored_name"],
            file_type=row["file_type"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            status=row["status"],
            progress=row["progress"],
            error_code=row["error_code"],
            error_message=row["error_message"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"] or 0,
            title=row["title"],
            author=row["author"],
            collection_id=row["collection_id"],
            collection_name=row["collection_name"],
            uploaded_at=row["uploaded_at"],
            indexed_at=row["indexed_at"],
            processed_at=row["processed_at"],
            word_count=row["word_count"],
            logical_pages=bool(row["logical_pages"]),
            warnings=tuple(json.loads(row["warnings"])) if row["warnings"] else (),
        )

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def get(self, doc_id: str) -> Document | None:
        row = self.conn.execute(f"{self._SELECT} WHERE d.id = ?", (doc_id,)).fetchone()
        return self._row_to_doc(row) if row else None

    def list_documents(
        self,
        search: str = "",
        file_types: list[str] | None = None,
        statuses: list[str] | None = None,
        collection_id: int | None = None,
        sort: Literal["newest", "oldest", "name"] = "newest",
    ) -> list[Document]:
        where, params = [], []
        if search.strip():
            where.append("(d.display_name LIKE ? ESCAPE '\\' OR d.title LIKE ? ESCAPE '\\')")
            term = (
                "%"
                + search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                + "%"
            )
            params += [term, term]
        if file_types:
            where.append(f"d.file_type IN ({','.join('?' * len(file_types))})")
            params += file_types
        if statuses:
            where.append(f"d.status IN ({','.join('?' * len(statuses))})")
            params += statuses
        if collection_id is not None:
            where.append("d.collection_id = ?")
            params.append(collection_id)
        order = {
            "newest": "d.uploaded_at DESC, d.rowid DESC",
            "oldest": "d.uploaded_at ASC, d.rowid ASC",
            "name": "LOWER(COALESCE(d.title, d.display_name)) ASC",
        }[sort]
        sql = self._SELECT + (" WHERE " + " AND ".join(where) if where else "")
        sql += f" ORDER BY {order}"
        return [self._row_to_doc(r) for r in self.conn.execute(sql, params).fetchall()]

    # ---------- collections ----------

    def create_collection(self, name: str) -> int:
        clean = " ".join(name.split())[:60]
        if not clean:
            raise ValueError("Collection name cannot be empty.")
        row = self.conn.execute("SELECT id FROM collections WHERE name = ?", (clean,)).fetchone()
        if row:
            return int(row["id"])
        with transaction(self.conn):
            cur = self.conn.execute("INSERT INTO collections (name) VALUES (?)", (clean,))
        return int(cur.lastrowid)

    def list_collections(self) -> list[Collection]:
        rows = self.conn.execute(
            """SELECT c.id, c.name, COUNT(d.id) AS n FROM collections c
               LEFT JOIN documents d ON d.collection_id = c.id
               GROUP BY c.id ORDER BY c.name"""
        ).fetchall()
        return [Collection(r["id"], r["name"], r["n"]) for r in rows]

    def set_collection(self, doc_id: str, collection_id: int | None) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE documents SET collection_id = ? WHERE id = ?", (collection_id, doc_id)
            )

    # ---------- pages and passages ----------

    def list_chunks(self, doc_id: str, page: int | None = None) -> list[StoredChunk]:
        sql = "SELECT id, ordinal, page_start, section, text FROM chunks WHERE document_id = ?"
        params: list = [doc_id]
        if page is not None:
            sql += " AND page_start = ?"
            params.append(page)
        rows = self.conn.execute(sql + " ORDER BY ordinal", params).fetchall()
        return [
            StoredChunk(r["id"], r["ordinal"], r["page_start"], r["section"], r["text"])
            for r in rows
        ]

    def pages_with_chunks(self, doc_id: str) -> list[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT page_start FROM chunks WHERE document_id = ? ORDER BY page_start",
            (doc_id,),
        ).fetchall()
        return [r[0] for r in rows]

    # ---------- preview ----------

    def file_path(self, doc: Document) -> Path:
        return self.settings.uploads_dir / doc.stored_name

    def preview_pdf_page(self, doc: Document, page_number: int = 1, zoom: float = 1.3) -> bytes:
        """Render one PDF page as PNG bytes (1-based page number)."""
        with pymupdf.open(self.file_path(doc)) as pdf:
            page = pdf.load_page(max(0, min(page_number - 1, pdf.page_count - 1)))
            return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")

    def preview_text(self, doc: Document, max_chars: int = 3000) -> str:
        path = self.file_path(doc)
        if doc.file_type == "txt":
            text = decode_text(path.read_bytes()) or ""
        elif doc.file_type == "docx":
            import docx

            text = "\n\n".join(p.text for p in docx.Document(str(path)).paragraphs if p.text)
        else:
            with pymupdf.open(path) as pdf:
                text = pdf.load_page(0).get_text()
        return text[:max_chars]

    # ---------- deletion ----------

    def delete(self, doc_id: str) -> bool:
        """Remove a document's vectors, rows, saved artifacts and stored file."""
        doc = self.get(doc_id)
        if doc is None:
            return False
        if self.vector_cleanup is not None:
            self.vector_cleanup(doc_id)
        with transaction(self.conn):
            # Artifacts (summaries, comparisons) keep copies of document text, so any artifact
            # that used this document is removed with it. document_ids is a JSON array.
            self.conn.execute(
                "DELETE FROM artifacts WHERE EXISTS"
                " (SELECT 1 FROM json_each(artifacts.document_ids) WHERE value = ?)",
                (doc_id,),
            )
            self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self.conn.execute(
                "INSERT INTO events (type, document_id) VALUES ('delete', ?)", (doc_id,)
            )
        prune_embedding_cache(self.conn)
        self.file_path(doc).unlink(missing_ok=True)
        log.info("document deleted id=%s", doc_id)
        return True

    def _event(self, event_type: str, doc_id: str | None = None) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO events (type, document_id) VALUES (?, ?)", (event_type, doc_id)
            )
