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


def documents():
    """Document service bound to the shared connection."""
    from knowledgepilot.services.documents import DocumentService

    return DocumentService(db(), get_settings())


@st.cache_resource(show_spinner=False)
def _worker(db_path: str):
    """One background worker per app process. Recovers interrupted jobs on start."""
    from knowledgepilot.services.ingestion import IngestionService
    from knowledgepilot.services.worker import ProcessingWorker

    s = get_settings()
    IngestionService(_connection(db_path), s).recover_interrupted()
    worker = ProcessingWorker(s)
    worker.notify()  # pick up anything still queued from a previous run
    return worker


def worker():
    db()
    return _worker(str(get_settings().db_path))


def ingestion():
    from knowledgepilot.services.ingestion import IngestionService

    return IngestionService(db(), get_settings())
