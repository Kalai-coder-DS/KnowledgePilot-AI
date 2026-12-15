"""Shared, cached resources for the Streamlit app."""

from __future__ import annotations

import sqlite3

import streamlit as st

from knowledgepilot.config import Settings, get_settings
from knowledgepilot.db import init_db
from knowledgepilot.utils.logging import setup_logging


def _read_streamlit_secrets() -> dict:
    """Top-level Streamlit secrets as a dict, or {} when there is no secrets file."""
    try:
        if not st.secrets.load_if_toml_exists():
            return {}
        return dict(st.secrets)
    except Exception:
        return {}


def copy_secrets_to_env(items: dict, environ: dict | None = None) -> bool:
    """Copy top-level text secrets (GEMINI_API_KEY, KP_*) into the environment.

    Keys already set in the environment win. Nested tables and lower-case keys are
    ignored. Booleans become "true"/"false". Returns True when anything was copied.
    """
    import os

    env = os.environ if environ is None else environ
    changed = False
    for key, value in items.items():
        if isinstance(value, (str, int, float, bool)) and key.isupper() and key not in env:
            env[key] = str(value).lower() if isinstance(value, bool) else str(value)
            changed = True
    return changed


_applied_secrets: tuple | None = None


def apply_streamlit_secrets() -> None:
    """On Streamlit Community Cloud, settings and the API key are pasted as "Secrets".

    Copies them into the environment so the same settings code works locally (.env)
    and in the cloud. Streamlit may already have put them in the environment itself,
    and it reloads them when they are edited while the app runs, so cached settings
    are refreshed whenever the secrets change. Values are never logged or shown.
    """
    global _applied_secrets
    items = _read_streamlit_secrets()
    copied = copy_secrets_to_env(items)
    fingerprint = tuple(
        sorted((k, str(v)) for k, v in items.items() if isinstance(v, (str, int, float, bool)))
    )
    if copied or fingerprint != _applied_secrets:
        _applied_secrets = fingerprint
        get_settings.cache_clear()


@st.cache_resource(show_spinner=False)
def _connection(db_path: str) -> sqlite3.Connection:
    from pathlib import Path

    return init_db(Path(db_path))


def settings() -> Settings:
    return get_settings()


def db() -> sqlite3.Connection:
    s = get_settings()
    s.ensure_dirs()
    setup_logging(s.log_level)
    return _connection(str(s.db_path))


@st.cache_resource(show_spinner=False)
def _embedder(model_name: str):
    """Created once per process; the model itself loads lazily on first use."""
    from knowledgepilot.adapters.embedder import create_embedder

    return create_embedder(model_name)


def embedder():
    return _embedder(get_settings().embedding_model)


def vector_store():
    from knowledgepilot.adapters.vector_store import ChromaVectorStore

    s = get_settings()
    return ChromaVectorStore(s.chroma_dir, s.embedding_model)


def documents():
    """Document service bound to the shared connection. Deletes also remove vectors."""
    from knowledgepilot.services.documents import DocumentService

    return DocumentService(db(), get_settings(), vector_cleanup=vector_store().delete_document)


@st.cache_resource(show_spinner=False)
def _reranker(model_name: str):
    """Created once; the cross-encoder loads lazily the first time reranking is used."""
    from knowledgepilot.adapters.reranker import create_reranker

    return create_reranker(model_name)


def retrieval():
    from knowledgepilot.services.retrieval import RetrievalService

    s = get_settings()
    return RetrievalService(
        db(),
        embedder(),
        vector_store(),
        _reranker(s.reranker_model),
        candidates=s.retrieval_candidates,
        top_k=s.top_k,
        threshold=s.similarity_threshold,
        strategy=s.retrieval_strategy,
        mmr_lambda=s.mmr_lambda,
    )


def llm():
    """The configured provider. Raises LLMError (e.g. MISSING_KEY) with a plain message.

    With KP_DAILY_AI_LIMIT set, every call is counted and refused once today's limit is
    reached, so a public demo cannot use up the owner's quota.
    """
    from knowledgepilot.adapters.llm import create_provider

    s = get_settings()
    provider = create_provider(s)
    if s.daily_ai_limit > 0:
        from knowledgepilot.services.demo import DailyLimitedProvider

        provider = DailyLimitedProvider(provider, db(), s.daily_ai_limit)
    return provider


@st.cache_resource(show_spinner=False)
def _seeded(db_path: str) -> int:
    """Adds the sample documents once per server process (only if the library is empty)."""
    from knowledgepilot.services.demo import seed_samples

    added = seed_samples(db(), documents())
    if added:
        worker().notify()
    return added


def seed_if_enabled() -> None:
    s = get_settings()
    if s.seed_samples:
        _seeded(str(s.db_path))


def answers():
    from knowledgepilot.services.answers import AnswerService

    return AnswerService(db(), retrieval(), llm(), get_settings())


def comparisons():
    """Comparison service. Works without an AI key for saved results and wording changes."""
    from knowledgepilot.adapters.llm import LLMError
    from knowledgepilot.services.comparison import ComparisonService

    try:
        provider = llm()
    except LLMError:
        provider = None
    return ComparisonService(db(), retrieval(), provider, get_settings())


def summaries():
    """Summary service. Saved summaries stay readable without an AI key."""
    from knowledgepilot.adapters.llm import LLMError
    from knowledgepilot.services.summaries import SummaryService

    try:
        provider = llm()
    except LLMError:
        provider = None
    pause = 0.0 if provider is None or provider.name == "mock" else 2.0
    return SummaryService(db(), provider, get_settings(), pause_s=pause)


def reports():
    from knowledgepilot.services.reports import ReportService

    return ReportService(db())


@st.cache_resource(show_spinner=False)
def _worker(db_path: str):
    """One background worker per app process. Recovers interrupted jobs on start."""
    from knowledgepilot.services.indexing import IndexingService
    from knowledgepilot.services.ingestion import IngestionService
    from knowledgepilot.services.worker import ProcessingWorker

    s = get_settings()
    conn = _connection(db_path)
    IngestionService(conn, s).recover_interrupted()
    IndexingService(conn, embedder(), vector_store()).mark_stale_models()
    worker = ProcessingWorker(s, embedder())
    worker.notify()  # pick up anything still queued from a previous run
    return worker


def worker():
    db()
    return _worker(str(get_settings().db_path))


def ingestion():
    from knowledgepilot.services.ingestion import IngestionService

    return IngestionService(db(), get_settings(), vector_cleanup=vector_store().delete_document)
