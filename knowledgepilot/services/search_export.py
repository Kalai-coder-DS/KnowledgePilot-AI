"""Export search results as Markdown or CSV (a list of sources to keep or share).

Only what the search actually returned is exported: document, location, similarity
and the passage text.
"""

from __future__ import annotations

import csv
import io
from datetime import UTC, datetime

from knowledgepilot.services.retrieval import STRATEGY_LABELS, SearchOutcome


def _location(p) -> str:
    return f"{p.page_word.title()} {p.page}"


def to_markdown(outcome: SearchOutcome) -> str:
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# KnowledgePilot AI search results",
        "",
        f"- **Query:** {outcome.query}",
        f"- **Method:** {STRATEGY_LABELS.get(outcome.strategy, outcome.strategy)}",
        f"- **Passages:** {len(outcome.passages)} of {outcome.candidates} considered",
        f"- **Similarity threshold:** {outcome.threshold:.2f}",
        f"- **Exported:** {when}",
        "",
    ]
    if not outcome.sufficient:
        lines += [
            "> No passage reached the similarity threshold, so these are weak matches.",
            "",
        ]
    for p in outcome.passages:
        quoted = "\n".join(f"> {line}" if line else ">" for line in p.text.splitlines())
        lines += [
            f"## {p.rank}. {p.document_label}, {_location(p)}",
            "",
            f"Similarity {p.similarity:.2f}"
            + (f" · rerank score {p.rerank_score:.2f}" if p.rerank_score is not None else ""),
            "",
            quoted,
            "",
        ]
    return "\n".join(lines)


def _safe_cell(value: str) -> str:
    """Stop spreadsheet apps from treating a cell as a formula (CSV injection)."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def to_csv(outcome: SearchOutcome) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["rank", "document", "location", "similarity", "rerank_score", "passage"])
    for p in outcome.passages:
        writer.writerow(
            [
                p.rank,
                _safe_cell(p.document_label),
                _location(p),
                f"{p.similarity:.4f}",
                "" if p.rerank_score is None else f"{p.rerank_score:.4f}",
                _safe_cell(p.text),
            ]
        )
    return buf.getvalue()
