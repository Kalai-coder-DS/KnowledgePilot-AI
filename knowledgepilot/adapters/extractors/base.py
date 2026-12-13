"""Shared types for text extractors."""

from __future__ import annotations

from dataclasses import dataclass, field


class ExtractionError(Exception):
    """Raised when a file cannot be read. ``code`` is stored on the document."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ExtractedPage:
    number: int  # 1-based. Real page for PDF, logical section for DOCX/TXT.
    text: str
    heading: str | None = None


@dataclass
class ExtractionResult:
    pages: list[ExtractedPage]
    logical_pages: bool  # True when "pages" are sections, not printed pages
    title: str | None = None
    author: str | None = None
    created: str | None = None
    image_pages: int = 0  # pages that carry images (for scanned-PDF detection)
    warnings: list[str] = field(default_factory=list)

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


LOGICAL_PAGE_CHARS = 3000


def split_logical_pages(
    blocks: list[tuple[str, str | None]], target: int = LOGICAL_PAGE_CHARS
) -> list[ExtractedPage]:
    """Group (text, heading) blocks into ~target-sized logical pages.

    Blocks are never split, so a paragraph always stays on one logical page.
    Each page remembers the most recent heading seen at its start.
    """
    pages: list[ExtractedPage] = []
    buf: list[str] = []
    size = 0
    page_heading: str | None = None
    current_heading: str | None = None
    for text, heading in blocks:
        if heading is not None:
            current_heading = heading
        if buf and size + len(text) > target:
            pages.append(ExtractedPage(len(pages) + 1, "\n\n".join(buf), page_heading))
            buf, size = [], 0
        if not buf:
            page_heading = current_heading
        buf.append(text)
        size += len(text) + 2
    if buf:
        pages.append(ExtractedPage(len(pages) + 1, "\n\n".join(buf), page_heading))
    return pages
