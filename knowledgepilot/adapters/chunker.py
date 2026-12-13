"""Page-aware recursive text chunking.

Each chunk comes from exactly one page, so every chunk has an exact page number
for citations. Text is split at the largest natural boundary that fits:
paragraphs, then lines, then sentences, then words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from knowledgepilot.utils.hashing import sha256_text

SPLITTER_VERSION = "recursive-v1"
_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    page: int
    section: str | None
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def content_hash(self) -> str:
        return sha256_text(self.text)


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    """Split text into pieces no longer than size, keeping separators attached."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = text.split(sep)
        pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
        out: list[str] = []
        for piece in pieces:
            if not piece:
                continue
            if len(piece) <= size:
                out.append(piece)
            else:
                out.extend(_split(piece, size, separators[i + 1 :]))
        return out
    # No separator left (e.g. a very long token): hard cut.
    return [text[j : j + size] for j in range(0, len(text), size)]


def _tail(text: str, overlap: int) -> str:
    """Last ~overlap characters, starting at a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail


def chunk_page_text(text: str, size: int, overlap: int) -> list[str]:
    if not text.strip():
        return []
    pieces = _split(text, size, _SEPARATORS)
    chunks: list[str] = []
    current = ""
    carried = 0  # length of the overlap text carried at the start of `current`
    for piece in pieces:
        if current and len(current) + len(piece) > size:
            chunks.append(current.strip())
            current = _tail(current, overlap)
            if len(current) + len(piece) > size:
                current = ""
            carried = len(current)
        current += piece
    new_text = current[carried:].strip()
    if new_text:
        small = len(new_text) < size * 0.2
        if chunks and small and len(chunks[-1]) + 1 + len(new_text) <= size:
            # Merge a tiny trailing fragment into the previous chunk.
            chunks[-1] = chunks[-1] + " " + new_text
        else:
            chunks.append(current.strip())
    return [re.sub(r"[ \t]+", " ", c).strip() for c in chunks if c.strip()]


def chunk_pages(pages: list[tuple[int, str, str | None]], size: int, overlap: int) -> list[Chunk]:
    """pages: (page_number, cleaned_text, heading). Returns chunks in reading order."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for number, text, heading in pages:
        for piece in chunk_page_text(text, size, overlap):
            chunks.append(Chunk(len(chunks), number, heading, piece))
    return chunks
