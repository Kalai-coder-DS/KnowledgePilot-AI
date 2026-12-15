"""Reports: saved answers, summaries and comparisons gathered into one document.

A report is built as a small list of blocks (headings, paragraphs, bullets, tables,
quotes). The same blocks are written to Markdown, DOCX and PDF, so the three exports
always contain the same content. Nothing new is generated here: every block comes from
results that are already saved, with their citations and source passages.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime

from knowledgepilot.db import transaction
from knowledgepilot.services.answers import AnswerService
from knowledgepilot.services.comparison import STATUS_LABELS, Comparison
from knowledgepilot.services.summaries import Item, Summary

# ---------- blocks ----------


@dataclass(frozen=True)
class Heading:
    text: str
    level: int = 1  # 1 = section, 2 = sub-section


@dataclass(frozen=True)
class Paragraph:
    text: str
    style: str = "normal"  # normal, muted, label


@dataclass(frozen=True)
class Bullets:
    items: tuple[str, ...]


@dataclass(frozen=True)
class Quote:
    source: str  # "[S1] Policy, Page 3"
    text: str


@dataclass(frozen=True)
class Table:
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


Block = Heading | Paragraph | Bullets | Quote | Table


@dataclass
class Report:
    title: str
    author: str
    created: str
    blocks: list[Block] = field(default_factory=list)
    sections: int = 0

    def add(self, *blocks: Block) -> None:
        self.blocks.extend(blocks)


# ---------- choices shown in the UI ----------


@dataclass(frozen=True)
class Choice:
    kind: str  # conversation, summary, comparison
    id: str
    label: str


def _excerpt(text: str | None, limit: int = 400) -> str:
    if not text:
        return "(source deleted)"
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rsplit(" ", 1)[0] + "..."


def _pages(item: Item, word: str) -> str:
    if not item.pages:
        return ""
    short = "p." if word == "page" else "s."
    return f" ({short} {', '.join(str(p) for p in item.pages)})"


class ReportService:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.answers = AnswerService(conn, None, None, None)  # read-only use

    def choices(self) -> dict[str, list[Choice]]:
        out: dict[str, list[Choice]] = {"conversation": [], "summary": [], "comparison": []}
        for c in self.answers.list_conversations():
            if c.messages:
                out["conversation"].append(Choice("conversation", c.id, c.title))
        rows = self.conn.execute(
            "SELECT id, kind, content, created_at FROM artifacts"
            " WHERE kind IN ('summary', 'comparison') ORDER BY id DESC"
        ).fetchall()
        for r in rows:
            data = json.loads(r["content"])
            if r["kind"] == "summary":
                label = (
                    f"{data['label']} ({data['length']}, {data['page_word']}s "
                    f"{data['first_page']}-{data['last_page']})"
                )
            else:
                label = " vs ".join(d["label"] for d in data["documents"])
            out[r["kind"]].append(
                Choice(r["kind"], str(r["id"]), f"{label} · {r['created_at'][:10]}")
            )
        return out

    # ----- section builders -----

    def _conversation(self, report: Report, conv_id: str, quotes: bool) -> None:
        title = next(
            (c.title for c in self.answers.list_conversations() if c.id == conv_id), "Questions"
        )
        report.add(Heading(f"Questions and answers: {title}", 1))
        question = ""
        for m in self.answers.messages(conv_id):
            if m.role == "user":
                question = m.content
                continue
            report.add(Heading(question, 2))
            if m.insufficient:
                report.add(Paragraph(m.content, "muted"))
                continue
            report.add(Paragraph(m.content))
            if m.interpretation:
                report.add(
                    Paragraph(
                        "Interpretation (the AI's reasoning, not quoted from the documents):",
                        "label",
                    ),
                    Paragraph(m.interpretation, "muted"),
                )
            flags = []
            if "citations_removed" in m.flags:
                flags.append("an invented citation was removed")
            if "no_citations" in m.flags:
                flags.append("the answer has no citations")
            if flags:
                report.add(Paragraph("Note: " + "; ".join(flags) + ".", "muted"))
            cited = m.cited_sources
            if cited:
                report.add(Paragraph("Sources", "label"))
                for c in cited:
                    where = f"{c.page_word.title()} {c.page}" if c.page else "page unknown"
                    label = f"[S{c.marker}] {c.label}, {where}"
                    if quotes:
                        report.add(Quote(label, _excerpt(c.text)))
                    else:
                        report.add(Bullets((label,)))
        report.sections += 1

    def _summary(self, report: Report, artifact_id: int) -> None:
        row = self.conn.execute(
            "SELECT content, created_at FROM artifacts WHERE id = ? AND kind = 'summary'",
            (artifact_id,),
        ).fetchone()
        if row is None:
            return
        s = Summary.from_json(row["content"], artifact_id, row["created_at"])
        w = s.page_word
        report.add(
            Heading(f"Summary: {s.label}", 1),
            Paragraph(
                f"{s.length.title()} summary of {w}s {s.first_page}-{s.last_page}"
                + (f", focus: {s.focus}" if s.focus else "")
                + f". Created {s.created_at} UTC.",
                "muted",
            ),
            Paragraph(" ".join(i.text + _pages(i, w) for i in s.summary)),
        )
        if s.key_points:
            report.add(
                Heading("Key points", 2),
                Bullets(tuple(i.text + _pages(i, w) for i in s.key_points)),
            )
        if s.topics:
            report.add(
                Heading("Topics", 2), Bullets(tuple(i.text + _pages(i, w) for i in s.topics))
            )
        if s.key_terms:
            report.add(
                Heading("Key terms", 2),
                Table(
                    ("Term", "Meaning in the document", w.title() + "s"),
                    tuple(
                        (i.text, i.definition or "", ", ".join(str(p) for p in i.pages))
                        for i in s.key_terms
                    ),
                ),
            )
        report.sections += 1

    def _comparison(self, report: Report, artifact_id: int, quotes: bool) -> None:
        row = self.conn.execute(
            "SELECT content, created_at FROM artifacts WHERE id = ? AND kind = 'comparison'",
            (artifact_id,),
        ).fetchone()
        if row is None:
            return
        c = Comparison.from_json(row["content"], artifact_id, row["created_at"])
        letters = [d["letter"] for d in c.documents]
        report.add(
            Heading("Comparison: " + " vs ".join(d["label"] for d in c.documents), 1),
            Bullets(tuple(f"{d['letter']}: {d['label']}" for d in c.documents)),
        )
        if c.overview:
            report.add(Paragraph(c.overview))
        report.add(
            Table(
                ("Topic", "Status", *letters),
                tuple(
                    (
                        t.topic,
                        STATUS_LABELS.get(t.status, t.status),
                        *(t.documents.get(x, "") for x in letters),
                    )
                    for t in c.topics
                ),
            )
        )
        used = sorted(
            {
                int(m)
                for t in c.topics
                for text in (t.summary, *t.documents.values())
                for m in re.findall(r"\[S(\d+)\]", text or "")
            }
        )
        if used:
            report.add(Paragraph("Sources", "label"))
            for marker in used:
                s = c.source(marker)
                if s is None:
                    continue
                label = f"[S{s.marker}] {s.letter}: {s.label}, {s.page_word.title()} {s.page}"
                report.add(Quote(label, _excerpt(s.text)) if quotes else Bullets((label,)))
        report.sections += 1

    def _documents(self, report: Report) -> None:
        rows = self.conn.execute(
            "SELECT COALESCE(title, display_name) AS label, file_type, page_count, chunk_count,"
            " logical_pages, status FROM documents ORDER BY label"
        ).fetchall()
        report.add(
            Heading("Documents in the workspace", 1),
            Table(
                ("Document", "Type", "Pages or sections", "Passages", "Status"),
                tuple(
                    (
                        r["label"],
                        r["file_type"].upper(),
                        f"{r['page_count'] or 0} {'sections' if r['logical_pages'] else 'pages'}",
                        str(r["chunk_count"] or 0),
                        r["status"],
                    )
                    for r in rows
                ),
            ),
        )

    # ----- building -----

    def build(
        self,
        title: str,
        selections: list[Choice],
        author: str = "",
        notes: str = "",
        include_documents: bool = False,
        include_quotes: bool = True,
    ) -> Report:
        title = " ".join(title.split())[:120] or "KnowledgePilot AI report"
        report = Report(
            title, " ".join(author.split())[:80], datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        )
        if notes.strip():
            report.add(Heading("Notes", 1))
            for para in re.split(r"\n\s*\n", notes.strip()):
                report.add(Paragraph(" ".join(para.split())))
        for choice in selections:
            if choice.kind == "conversation":
                self._conversation(report, choice.id, include_quotes)
            elif choice.kind == "summary":
                self._summary(report, int(choice.id))
            elif choice.kind == "comparison":
                self._comparison(report, int(choice.id), include_quotes)
        if include_documents:
            self._documents(report)
        if not report.blocks:
            raise ValueError("Choose at least one item, or write some notes.")
        return report

    def record_export(self, fmt: str, sections: int) -> None:
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO events (type, value) VALUES (?, ?)", (f"export_{fmt}", sections)
            )


def safe_filename(title: str, ext: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip("-._")[:60] or "report"
    return f"{stem}.{ext}"
