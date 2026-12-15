"""Shared, cached resources for the Streamlit app."""

from __future__ import annotations

import sqlite3

import streamlit as st

from knowledgepilot.config import Settings, get_settings
from knowledgepilot.db import init_db
from knowledgepilot.utils.logging import setup_logging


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
    """The configured provider. Raises LLMError (e.g. MISSING_KEY) with a plain message."""
    from knowledgepilot.adapters.llm import create_provider

    return create_provider(get_settings())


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
