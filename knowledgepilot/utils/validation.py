"""Upload validation.

Nothing about an upload is trusted: the extension is only a claim, so the file's
bytes are checked against it, and the file is opened to make sure it is readable.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import PurePath

import pymupdf
from charset_normalizer import from_bytes

ALLOWED_TYPES = ("pdf", "docx", "txt")
MAX_DOCX_UNCOMPRESSED = 100 * 1024 * 1024  # zip-bomb guard
_TXT_SNIFF_BYTES = 64 * 1024


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    file_type: str | None = None
    error_code: str | None = None
    message: str | None = None
    page_count: int | None = None
    title: str | None = None
    author: str | None = None

    @classmethod
    def fail(cls, code: str, message: str) -> ValidationResult:
        return cls(ok=False, error_code=code, message=message)


def sanitize_display_name(name: str, max_len: int = 120) -> str:
    """Make a filename safe to show. It is never used as a path."""
    base = PurePath(name.replace("\\", "/")).name  # drop any directory parts
    base = unicodedata.normalize("NFKC", base)
    base = "".join(ch for ch in base if ch.isprintable())
    base = re.sub(r"[<>:\"/\\|?*]", "_", base).strip(" .")
    if not base:
        base = "untitled"
    if len(base) > max_len:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: max_len - len(ext) - 1] + dot + ext) if dot else base[:max_len]
    return base


def claimed_type(name: str) -> str | None:
    ext = PurePath(name).suffix.lower().lstrip(".")
    return ext if ext in ALLOWED_TYPES else None


def _check_pdf(data: bytes, max_pages: int) -> ValidationResult:
    if not data.startswith(b"%PDF-"):
        return ValidationResult.fail(
            "TYPE_MISMATCH", "This file is named .pdf but its contents are not a PDF."
        )
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        return ValidationResult.fail(
            "CORRUPTED", "We couldn't open this PDF. It may be damaged or incomplete."
        )
    with doc:
        if doc.needs_pass or doc.is_encrypted:
            return ValidationResult.fail(
                "ENCRYPTED", "This PDF is password-protected. Please upload an unlocked copy."
            )
        pages = doc.page_count
        if pages == 0:
            return ValidationResult.fail("EMPTY", "This PDF has no pages.")
        if pages > max_pages:
            return ValidationResult.fail(
                "TOO_MANY_PAGES", f"This PDF has {pages:,} pages. The limit is {max_pages:,}."
            )
        meta = doc.metadata or {}
        return ValidationResult(
            ok=True,
            file_type="pdf",
            page_count=pages,
            title=(meta.get("title") or "").strip() or None,
            author=(meta.get("author") or "").strip() or None,
        )


def _check_docx(data: bytes) -> ValidationResult:
    mismatch = ValidationResult.fail(
        "TYPE_MISMATCH", "This file is named .docx but its contents are not a Word document."
    )
    if not data.startswith(b"PK"):
        return mismatch
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names:
                return mismatch
            if sum(info.file_size for info in zf.infolist()) > MAX_DOCX_UNCOMPRESSED:
                return ValidationResult.fail(
                    "TOO_LARGE", "This Word document expands to more than 100 MB."
                )
    except zipfile.BadZipFile:
        return ValidationResult.fail(
            "CORRUPTED", "We couldn't open this Word document. It may be damaged."
        )
    try:
        import docx

        document = docx.Document(io.BytesIO(data))
        props = document.core_properties
    except Exception:
        return ValidationResult.fail(
            "CORRUPTED", "We couldn't open this Word document. It may be damaged."
        )
    return ValidationResult(
        ok=True,
        file_type="docx",
        title=(props.title or "").strip() or None,
        author=(props.author or "").strip() or None,
    )


def decode_text(data: bytes) -> str | None:
    """Decode text bytes. Returns None if the bytes are not text.

    Order: UTF-16 with BOM, UTF-8, then Windows-1252 (the usual encoding for older
    Windows text files), then automatic detection as a last resort.
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            return None
    if b"\x00" in data[:_TXT_SNIFF_BYTES]:
        return None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if _looks_like_text(text):
            return text
    best = from_bytes(data).best()
    return str(best) if best is not None and _looks_like_text(str(best)) else None


def _looks_like_text(text: str) -> bool:
    """Reject binary data that happens to decode: too many control characters."""
    sample = text[:_TXT_SNIFF_BYTES]
    if not sample:
        return True
    controls = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\n\r\t\f")
    return controls / len(sample) < 0.02


def _check_txt(data: bytes) -> ValidationResult:
    text = decode_text(data)
    if text is None:
        return ValidationResult.fail(
            "TYPE_MISMATCH", "This file is named .txt but does not contain readable text."
        )
    if not text.strip():
        return ValidationResult.fail("EMPTY", "This text file is empty.")
    return ValidationResult(ok=True, file_type="txt")


def validate_upload(name: str, data: bytes, max_bytes: int, max_pages: int) -> ValidationResult:
    file_type = claimed_type(name)
    if file_type is None:
        return ValidationResult.fail(
            "UNSUPPORTED_TYPE", "Only PDF, DOCX and TXT files are supported."
        )
    if len(data) == 0:
        return ValidationResult.fail("EMPTY", "This file is empty (0 bytes).")
    if len(data) > max_bytes:
        mb = max_bytes // (1024 * 1024)
        return ValidationResult.fail("TOO_LARGE", f"Files must be {mb} MB or smaller.")
    if file_type == "pdf":
        return _check_pdf(data, max_pages)
    if file_type == "docx":
        return _check_docx(data)
    return _check_txt(data)
