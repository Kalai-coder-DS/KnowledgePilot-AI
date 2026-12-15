"""Safeguards for running KnowledgePilot as a public demo (for example on Streamlit Cloud).

- ``DailyLimitedProvider`` caps AI calls per day for the whole app, so visitors cannot
  use up the owner's Gemini quota. Calls are counted in the events table.
- ``seed_samples`` adds the six fictional evaluation documents when the library is
  empty, so a visitor can try every feature without uploading anything.
- ``access_code_ok`` compares an entered access code in constant time.

Nothing here is active unless the matching KP_* setting is set.
"""

from __future__ import annotations

import hmac
import logging
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from knowledgepilot.adapters.llm.base import LLMError
from knowledgepilot.db import transaction

log = logging.getLogger("knowledgepilot.demo")

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_COLLECTION = "Sample documents"


def ai_calls_today(conn: sqlite3.Connection) -> int:
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM events WHERE type = 'ai_call' AND date(created_at) = date('now')"
        ).fetchone()[0]
    )


class DailyLimitedProvider:
    """Wraps any provider; refuses new calls once today's limit (UTC day) is reached."""

    def __init__(self, inner, conn: sqlite3.Connection, limit: int) -> None:
        self.inner = inner
        self.conn = conn
        self.limit = limit
        self.name = inner.name
        self.model = inner.model

    @property
    def last_model(self) -> str:
        return getattr(self.inner, "last_model", None) or self.inner.model

    def remaining(self) -> int:
        return max(0, self.limit - ai_calls_today(self.conn))

    def _take(self) -> None:
        with transaction(self.conn):
            used = ai_calls_today(self.conn)
            if used >= self.limit:
                raise LLMError(
                    "DEMO_LIMIT",
                    f"This demo allows {self.limit} AI requests per day and today's are used "
                    "up. Search and the Library still work. The limit resets at 00:00 UTC "
                    "(5:30 AM in India).",
                )
            self.conn.execute("INSERT INTO events (type) VALUES ('ai_call')")

    def generate(self, system: str, prompt: str) -> str:
        self._take()
        return self.inner.generate(system, prompt)

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        self._take()
        yield from self.inner.stream(system, prompt)


def access_code_ok(entered: str, expected: str) -> bool:
    return bool(expected) and hmac.compare_digest(
        entered.strip().encode("utf-8"), expected.strip().encode("utf-8")
    )


def seed_samples(conn: sqlite3.Connection, documents, eval_dir: Path | None = None) -> int:
    """Add the fictional sample documents if the library is empty. Returns how many."""
    if conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]:
        return 0
    from knowledgepilot.evaluation import build_file, load_dataset

    dataset = load_dataset(eval_dir or ROOT / "eval")
    collection = documents.create_collection(SAMPLE_COLLECTION)
    added = 0
    for doc in dataset.documents:
        name, data = build_file(doc)
        ext = name.rsplit(".", 1)[-1]
        outcome = documents.add_upload(f"{doc.title}.{ext}", data, collection)
        added += int(outcome.result == "added")
    log.info("seeded %d sample documents", added)
    return added
