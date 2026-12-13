"""PDF text extraction with PyMuPDF, one entry per printed page."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from .base import ExtractedPage, ExtractionError, ExtractionResult


def _join_lines(block_text: str) -> str:
    """Join the visual lines of one PDF text block into a paragraph.

    PDFs break lines for layout, not meaning. A trailing hyphen before a lowercase
    letter is a word split across lines, so it is removed.
    """
    lines = [ln.strip() for ln in block_text.split("\n") if ln.strip()]
    out = ""
    for line in lines:
        if out.endswith("-") and line[:1].islower():
            out = out[:-1] + line
        elif out:
            out += " " + line
        else:
            out = line
    return out


def page_text(page: pymupdf.Page) -> str:
    """Text of one page as paragraphs, in reading order (top-to-bottom, left-to-right)."""
    blocks = page.get_text("blocks", sort=True)
    paragraphs = [_join_lines(b[4]) for b in blocks if b[6] == 0]
    return "\n\n".join(p for p in paragraphs if p)


def extract_pdf(path: Path) -> ExtractionResult:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise ExtractionError("CORRUPTED", "We couldn't open this PDF.") from exc
    with doc:
        if doc.needs_pass:
            raise ExtractionError("ENCRYPTED", "This PDF is password-protected.")
        pages: list[ExtractedPage] = []
        image_pages = 0
        warnings: list[str] = []
        for index in range(doc.page_count):
            try:
                page = doc.load_page(index)
                text = page_text(page)
                if page.get_images(full=False):
                    image_pages += 1
            except Exception:
                warnings.append(f"Page {index + 1} could not be read and was skipped.")
                text = ""
            pages.append(ExtractedPage(index + 1, text))
        meta = doc.metadata or {}
        return ExtractionResult(
            pages=pages,
            logical_pages=False,
            title=(meta.get("title") or "").strip() or None,
            author=(meta.get("author") or "").strip() or None,
            created=(meta.get("creationDate") or "").strip() or None,
            image_pages=image_pages,
            warnings=warnings,
        )
