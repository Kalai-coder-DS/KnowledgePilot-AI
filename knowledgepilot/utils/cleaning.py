"""Text cleaning applied after extraction and before chunking.

Cleaning never moves text between pages, so page numbers stay correct.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t  -​　]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_DIGITS = re.compile(r"\d+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # "informa-\ntion" -> "information"
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MANY_NEWLINES.sub("\n\n", text).strip()


def _line_key(line: str) -> str:
    return _DIGITS.sub("#", line.strip().lower())


def remove_repeated_edges(pages: list[str], min_pages: int = 3, share: float = 0.6) -> list[str]:
    """Drop header/footer lines that repeat on most pages (e.g. 'Page 3 of 10').

    Only the first and last two non-empty lines of each page are considered, and
    digits are ignored when comparing, so changing page numbers still match.
    """
    if len(pages) < min_pages:
        return pages

    def edge_count(n_lines: int) -> int:
        # Short pages: only the very first/last line can be a header or footer.
        return 2 if n_lines >= 6 else 1

    counts: Counter[str] = Counter()
    for text in pages:
        lines = [ln for ln in text.split("\n") if ln.strip()]
        k = edge_count(len(lines))
        edge = {_line_key(ln) for ln in lines[:k] + lines[-k:] if len(ln) <= 120}
        counts.update(k for k in edge if k)
    threshold = max(2, int(len(pages) * share))
    repeated = {k for k, n in counts.items() if n >= threshold}
    if not repeated:
        return pages

    cleaned = []
    for text in pages:
        lines = text.split("\n")
        non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
        k = edge_count(len(non_empty))
        edge_idx = set(non_empty[:k] + non_empty[-k:])
        kept = [
            ln for i, ln in enumerate(lines) if not (i in edge_idx and _line_key(ln) in repeated)
        ]
        cleaned.append("\n".join(kept).strip())
    return cleaned


def clean_pages(pages: list[str]) -> list[str]:
    normalized = [normalize(p) for p in pages]
    return remove_repeated_edges(normalized)
