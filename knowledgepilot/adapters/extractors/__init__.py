"""Text extractors for each supported file type."""

from __future__ import annotations

from pathlib import Path

from .base import ExtractedPage, ExtractionError, ExtractionResult
from .docx import extract_docx
from .pdf import extract_pdf
from .txt import extract_txt

_EXTRACTORS = {"pdf": extract_pdf, "docx": extract_docx, "txt": extract_txt}


def extract(path: Path, file_type: str) -> ExtractionResult:
    try:
        extractor = _EXTRACTORS[file_type]
    except KeyError as exc:
        raise ExtractionError("UNSUPPORTED_TYPE", f"Unsupported file type: {file_type}") from exc
    return extractor(path)


__all__ = ["ExtractedPage", "ExtractionError", "ExtractionResult", "extract"]
