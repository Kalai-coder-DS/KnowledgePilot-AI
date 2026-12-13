"""DOCX extraction: paragraphs and tables in document order, grouped into sections."""

from __future__ import annotations

from pathlib import Path

import docx
from docx.document import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from .base import ExtractionError, ExtractionResult, split_logical_pages


def _iter_blocks(document: DocxDocument):
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield Table(child, document)


def _table_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            value = " ".join(cell.text.split())
            if not cells or cells[-1] != value:  # merged cells repeat their text
                cells.append(value)
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def extract_docx(path: Path) -> ExtractionResult:
    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise ExtractionError("CORRUPTED", "We couldn't open this Word document.") from exc

    blocks: list[tuple[str, str | None]] = []
    for block in _iter_blocks(document):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style = (block.style.name or "") if block.style is not None else ""
            is_heading = style.startswith("Heading") or style == "Title"
            blocks.append((text, text[:120] if is_heading else None))
        else:
            text = _table_text(block)
            if text:
                blocks.append((text, None))

    props = document.core_properties
    return ExtractionResult(
        pages=split_logical_pages(blocks),
        logical_pages=True,
        title=(props.title or "").strip() or None,
        author=(props.author or "").strip() or None,
        created=props.created.isoformat() if props.created else None,
    )
