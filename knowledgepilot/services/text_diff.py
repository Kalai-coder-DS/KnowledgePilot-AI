"""Exact wording changes between two documents (for example two versions of a policy).

No AI is involved: both files are re-read with the same extraction and cleaning used
for indexing, split into sentences, and aligned with difflib. Each change keeps the page
(or section) it appears on in each document.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

from knowledgepilot.adapters.extractors import extract
from knowledgepilot.utils.cleaning import clean_pages

MAX_SENTENCES = 6000  # per document; beyond this the comparison would be too slow
_SPLIT = re.compile(r"(?<=[.!?;:])\s+|\n+")


@dataclass(frozen=True)
class Sentence:
    text: str
    page: int


@dataclass(frozen=True)
class Change:
    kind: str  # "changed", "removed" (only in A), "added" (only in B)
    old: str | None
    old_page: int | None
    new: str | None
    new_page: int | None


@dataclass(frozen=True)
class DiffResult:
    changes: list[Change]
    unchanged: int  # sentences identical in both
    total_a: int
    total_b: int
    truncated: bool = False

    @property
    def similarity(self) -> float:
        """Share of sentences that are identical, from 0 to 1."""
        total = self.total_a + self.total_b
        return (2 * self.unchanged / total) if total else 1.0


def sentences(pages: list[str]) -> list[Sentence]:
    out = []
    for number, text in enumerate(pages, start=1):
        for part in _SPLIT.split(text):
            clean = " ".join(part.split())
            if len(clean) >= 3:
                out.append(Sentence(clean, number))
    return out


def _key(s: Sentence) -> str:
    # Compare ignoring case and punctuation spacing so layout noise is not a "change".
    return re.sub(r"\W+", " ", s.text.lower()).strip()


def diff_sentences(a: list[Sentence], b: list[Sentence]) -> DiffResult:
    truncated = len(a) > MAX_SENTENCES or len(b) > MAX_SENTENCES
    a, b = a[:MAX_SENTENCES], b[:MAX_SENTENCES]
    matcher = difflib.SequenceMatcher(None, [_key(s) for s in a], [_key(s) for s in b], False)
    changes: list[Change] = []
    unchanged = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            unchanged += i2 - i1
            continue
        old, new = a[i1:i2], b[j1:j2]
        for k in range(max(len(old), len(new))):
            o = old[k] if k < len(old) else None
            n = new[k] if k < len(new) else None
            kind = "changed" if o and n else ("removed" if o else "added")
            changes.append(
                Change(
                    kind,
                    o.text if o else None,
                    o.page if o else None,
                    n.text if n else None,
                    n.page if n else None,
                )
            )
    return DiffResult(changes, unchanged, len(a), len(b), truncated)


def document_sentences(path: Path, file_type: str) -> list[Sentence]:
    result = extract(path, file_type)
    return sentences(clean_pages([p.text for p in result.pages]))


def word_diff_html(old: str, new: str) -> tuple[str, str]:
    """Mark removed words in ``old`` and added words in ``new``. Output is escaped HTML."""
    from html import escape

    a, b = old.split(), new.split()
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    left, right = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        old_part, new_part = escape(" ".join(a[i1:i2])), escape(" ".join(b[j1:j2]))
        if tag == "equal":
            left.append(old_part)
            right.append(new_part)
            continue
        if old_part:
            left.append(f'<del class="kp-del">{old_part}</del>')
        if new_part:
            right.append(f'<ins class="kp-ins">{new_part}</ins>')
    return " ".join(left), " ".join(right)
