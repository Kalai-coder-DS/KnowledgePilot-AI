"""Grounded question answering with verified citations.

Steps for one question:

1. Rewrite a follow-up into a standalone question using the last few turns
   (skipped for the first question of a conversation).
2. Retrieve passages (see RetrievalService). If the best similarity is below the
   threshold, stop here: no AI call is made and the app says it could not find enough.
3. Number the passages [S1]..[Sn] (capped by KP_MAX_CONTEXT_CHARS) and ask the model to
   answer from them only, citing a source after each claim.
4. Check every [S#] in the reply. Markers that do not match a passage that was sent are
   removed and the answer is flagged. Citations map to stored chunk ids, documents and
   pages, so every source shown in the app points at real text.
5. Save the question, answer, interpretation, flags and citations in SQLite.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field, replace

from knowledgepilot.adapters.llm.base import LLMError, LLMProvider
from knowledgepilot.config import Settings
from knowledgepilot.db import transaction
from knowledgepilot.services.prompts import (
    INSUFFICIENT_PHRASE,
    REWRITE_SYSTEM,
    SYSTEM_PROMPT,
    ContextPassage,
    build_answer_prompt,
    build_rewrite_prompt,
)
from knowledgepilot.services.retrieval import RetrievalService, RetrievedPassage, SearchOutcome

log = logging.getLogger("knowledgepilot.answers")

_CITE_GROUP = re.compile(r"\[\s*(S\s*\d+(?:\s*[,;]\s*S?\s*\d+)*)\s*\]", re.IGNORECASE)
_SECTION = re.compile(r"^\s*\**\s*(answer|interpretation)\s*\**\s*:\s*\**\s*", re.I | re.M)
_NOTHING = {"", "none", "none.", "n/a", "-", "no interpretation."}


# ---------- pure helpers (unit-tested) ----------


def split_sections(raw: str) -> tuple[str, str | None]:
    """Split the model reply into (answer, interpretation)."""
    parts = _SECTION.split(raw.strip())
    if len(parts) < 3:  # no labels: the whole reply is the answer
        return raw.strip(), None
    answer, interpretation = parts[0].strip(), None
    for label, body in zip(parts[1::2], parts[2::2], strict=True):
        if label.lower() == "answer":
            answer = (answer + "\n" + body).strip() if answer else body.strip()
        else:
            interpretation = body.strip()
    if interpretation is not None and interpretation.lower() in _NOTHING:
        interpretation = None
    return answer, interpretation


def verify_citations(text: str, valid: set[int]) -> tuple[str, list[int], int]:
    """Keep only markers that point at passages that were sent.

    Returns (cleaned text, markers used in order of first use, number removed).
    """
    used: list[int] = []
    removed = 0

    def fix(match: re.Match) -> str:
        nonlocal removed
        keep = []
        for part in re.split(r"[,;]", match.group(1)):
            digits = re.sub(r"\D", "", part)
            if not digits:
                continue
            n = int(digits)
            if n in valid:
                keep.append(n)
                if n not in used:
                    used.append(n)
            else:
                removed += 1
        return "".join(f"[S{n}]" for n in keep)

    cleaned = _CITE_GROUP.sub(fix, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)  # tidy spaces left by removals
    return cleaned.strip(), used, removed


def is_refusal(answer: str) -> bool:
    norm = re.sub(r"\s+", " ", answer).strip().lower()
    return INSUFFICIENT_PHRASE.lower().rstrip(".") in norm and len(norm) < 2 * len(
        INSUFFICIENT_PHRASE
    )


# ---------- data ----------


@dataclass(frozen=True)
class AnswerCitation:
    marker: int
    chunk_id: str | None
    document_id: str | None
    label: str
    page: int | None
    page_word: str
    similarity: float
    text: str | None  # None when the source document was deleted later
    cited: bool


@dataclass(frozen=True)
class Message:
    id: int
    role: str
    content: str
    created_at: str
    interpretation: str | None = None
    insufficient: bool = False
    rewritten_query: str | None = None
    flags: tuple[str, ...] = ()
    model: str | None = None
    latency_ms: int | None = None
    citations: tuple[AnswerCitation, ...] = ()

    @property
    def cited_sources(self) -> list[AnswerCitation]:
        return [c for c in self.citations if c.cited]


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    updated_at: str
    messages: int


@dataclass
class Prepared:
    question: str
    search_query: str
    conversation_id: str | None
    scope: dict
    outcome: SearchOutcome
    context: list[RetrievedPassage]
    prompt: str | None  # None when no AI call is needed
    started: float = field(default_factory=time.perf_counter)

    @property
    def needs_model(self) -> bool:
        return self.prompt is not None


# ---------- service ----------


class AnswerService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        retrieval: RetrievalService,
        provider: LLMProvider,
        settings: Settings,
    ) -> None:
        self.conn = conn
        self.retrieval = retrieval
        self.provider = provider
        self.settings = settings

    # ----- conversations -----

    def list_conversations(self) -> list[Conversation]:
        rows = self.conn.execute(
            """SELECT c.id, c.title, c.updated_at, COUNT(m.id) AS n FROM conversations c
               LEFT JOIN messages m ON m.conversation_id = c.id
               GROUP BY c.id ORDER BY c.updated_at DESC, c.rowid DESC"""
        ).fetchall()
        return [Conversation(r["id"], r["title"], r["updated_at"], r["n"]) for r in rows]

    def delete_conversation(self, conversation_id: str) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def scope_of(self, conversation_id: str) -> dict:
        row = self.conn.execute(
            "SELECT scope_json FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        return json.loads(row["scope_json"]) if row else {}

    def messages(self, conversation_id: str) -> list[Message]:
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
        ).fetchall()
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        marks = ",".join("?" * len(ids))
        cites = self.conn.execute(
            "SELECT ci.*, ch.text AS chunk_text FROM citations ci"  # noqa: S608
            f" LEFT JOIN chunks ch ON ch.id = ci.chunk_id WHERE ci.message_id IN ({marks})"
            " ORDER BY ci.message_id, CAST(SUBSTR(ci.marker, 2) AS INTEGER)",
            ids,
        ).fetchall()
        by_message: dict[int, list[AnswerCitation]] = {}
        for c in cites:
            by_message.setdefault(c["message_id"], []).append(
                AnswerCitation(
                    marker=int(c["marker"][1:]),
                    chunk_id=c["chunk_id"],
                    document_id=c["document_id"],
                    label=c["label"] or "Deleted document",
                    page=c["page_start"],
                    page_word=c["page_word"],
                    similarity=c["score"],
                    text=c["chunk_text"],
                    cited=bool(c["cited"]),
                )
            )
        return [
            Message(
                id=r["id"],
                role=r["role"],
                content=r["content"],
                created_at=r["created_at"],
                interpretation=r["interpretation"],
                insufficient=bool(r["insufficient"]),
                rewritten_query=r["rewritten_query"],
                flags=tuple(json.loads(r["flags"]) if r["flags"] else ()),
                model=r["model"],
                latency_ms=r["latency_ms"],
                citations=tuple(by_message.get(r["id"], ())),
            )
            for r in rows
        ]

    # ----- answering -----

    def _history(self, conversation_id: str) -> list[tuple[str, str]]:
        turns = self.settings.conversation_turns
        if turns == 0:
            return []
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, 2 * turns),
        ).fetchall()
        return [(r["role"], r["content"][:1500]) for r in reversed(rows)]

    def _rewrite(self, conversation_id: str | None, question: str) -> str:
        if not conversation_id:
            return question
        history = self._history(conversation_id)
        if not history:
            return question
        try:
            text = self.provider.generate(REWRITE_SYSTEM, build_rewrite_prompt(history, question))
        except LLMError as exc:
            log.warning("rewrite failed code=%s; using the original question", exc.code)
            return question
        rewritten = " ".join(text.split()).strip().strip('"')
        return rewritten[:500] if rewritten else question

    def _context(self, passages: list[RetrievedPassage]) -> list[RetrievedPassage]:
        budget = self.settings.max_context_chars
        chosen = []
        for p in passages:
            if budget <= 0:
                break
            if len(p.text) > budget:
                if chosen:
                    break
                p = replace(p, text=p.text[:budget])
            chosen.append(p)
            budget -= len(p.text)
        return chosen

    def prepare(
        self,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
        collection_id: int | None = None,
    ) -> Prepared:
        question = " ".join(question.split())
        if not question:
            raise ValueError("The question is empty.")
        started = time.perf_counter()
        search_query = self._rewrite(conversation_id, question)
        outcome = self.retrieval.retrieve(
            search_query, document_ids=document_ids, collection_id=collection_id
        )
        scope = {"document_ids": document_ids, "collection_id": collection_id}
        if not outcome.sufficient:
            return Prepared(
                question, search_query, conversation_id, scope, outcome, [], None, started
            )
        context = self._context(outcome.passages)
        prompt = build_answer_prompt(
            search_query,
            [
                ContextPassage(i, p.document_label, f"{p.page_word.title()} {p.page}", p.text)
                for i, p in enumerate(context, start=1)
            ],
        )
        return Prepared(
            question, search_query, conversation_id, scope, outcome, context, prompt, started
        )

    def stream(self, prepared: Prepared) -> Iterator[str]:
        if not prepared.needs_model:
            yield INSUFFICIENT_PHRASE
            return
        yield from self.provider.stream(SYSTEM_PROMPT, prepared.prompt)

    def finalize(self, prepared: Prepared, raw: str | None) -> tuple[str, Message]:
        """Verify and save. Returns (conversation id, saved assistant message)."""
        flags: list[str] = []
        interpretation = None
        if not prepared.needs_model:
            answer, insufficient, used = INSUFFICIENT_PHRASE, True, []
            flags.append("below_threshold")
            sources = prepared.outcome.passages  # shown as "closest passages", not cited
        else:
            answer, interpretation = split_sections(raw or "")
            answer, used, removed = verify_citations(
                answer, set(range(1, len(prepared.context) + 1))
            )
            if interpretation:
                interpretation, _, removed_i = verify_citations(
                    interpretation, set(range(1, len(prepared.context) + 1))
                )
                removed += removed_i
            insufficient = is_refusal(answer)
            if insufficient:
                answer, interpretation, used = INSUFFICIENT_PHRASE, None, []
                flags.append("model_refused")
            if removed:
                flags.append("citations_removed")
            if not insufficient and not used:
                flags.append("no_citations")
            sources = prepared.context
        latency = int((time.perf_counter() - prepared.started) * 1000)
        model = (
            getattr(self.provider, "last_model", None) or self.provider.model
            if prepared.needs_model
            else None
        )
        rewritten = prepared.search_query if prepared.search_query != prepared.question else None

        with transaction(self.conn):
            conv = prepared.conversation_id
            if conv is None:
                conv = uuid.uuid4().hex
                title = prepared.question[:60] + ("..." if len(prepared.question) > 60 else "")
                self.conn.execute(
                    "INSERT INTO conversations (id, title, scope_json) VALUES (?, ?, ?)",
                    (conv, title, json.dumps(prepared.scope)),
                )
            else:
                self.conn.execute(
                    "UPDATE conversations SET scope_json = ?, updated_at = datetime('now')"
                    " WHERE id = ?",
                    (json.dumps(prepared.scope), conv),
                )
            self.conn.execute(
                "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'user', ?)",
                (conv, prepared.question),
            )
            cur = self.conn.execute(
                """INSERT INTO messages (conversation_id, role, content, rewritten_query,
                   insufficient, model, latency_ms, interpretation, flags)
                   VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conv,
                    answer,
                    rewritten,
                    int(insufficient),
                    model,
                    latency,
                    interpretation,
                    json.dumps(flags) if flags else None,
                ),
            )
            message_id = cur.lastrowid
            self.conn.executemany(
                """INSERT INTO citations (message_id, marker, chunk_id, document_id, page_start,
                   score, cited, page_word, label) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        message_id,
                        f"S{i}",
                        p.chunk_id,
                        p.document_id,
                        p.page,
                        p.similarity,
                        int(i in used),
                        p.page_word,
                        p.document_label,
                    )
                    for i, p in enumerate(sources, start=1)
                ],
            )
            self.conn.execute(
                "INSERT INTO events (type, duration_ms, value) VALUES ('answer', ?, ?)",
                (latency, int(insufficient)),
            )
        log.info(
            "answered conv=%s insufficient=%s cited=%d flags=%s ms=%d",
            conv,
            insufficient,
            len(used),
            flags,
            latency,
        )  # question and answer text are never logged
        saved = next(m for m in self.messages(conv) if m.id == message_id)
        return conv, saved

    def ask(
        self,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
        collection_id: int | None = None,
    ) -> tuple[str, Message]:
        """Non-streaming convenience used by tests and the evaluation script."""
        prepared = self.prepare(question, conversation_id, document_ids, collection_id)
        raw = (
            self.provider.generate(SYSTEM_PROMPT, prepared.prompt) if prepared.needs_model else None
        )
        return self.finalize(prepared, raw)
