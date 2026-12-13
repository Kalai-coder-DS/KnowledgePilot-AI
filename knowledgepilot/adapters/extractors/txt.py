"""Plain-text extraction with encoding detection, grouped into sections."""

from __future__ import annotations

import re
from pathlib import Path

from knowledgepilot.utils.validation import decode_text

from .base import ExtractionError, ExtractionResult, split_logical_pages


def extract_txt(path: Path) -> ExtractionResult:
    text = decode_text(path.read_bytes())
    if text is None:
        raise ExtractionError("NOT_TEXT", "This file does not contain readable text.")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return ExtractionResult(
        pages=split_logical_pages([(p, None) for p in paragraphs]),
        logical_pages=True,
    )
