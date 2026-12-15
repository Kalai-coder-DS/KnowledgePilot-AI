"""Public-demo safeguards: daily AI cap, access code, sample documents."""

import pytest
from streamlit.testing.v1 import AppTest

from knowledgepilot.adapters.llm.base import LLMError
from knowledgepilot.adapters.llm.mock import MockProvider
from knowledgepilot.config import get_settings
from knowledgepilot.db import init_db
from knowledgepilot.services.demo import (
    DailyLimitedProvider,
    access_code_ok,
    ai_calls_today,
    seed_samples,
)
from knowledgepilot.services.documents import DocumentService
from tests.e2e.test_app_smoke import ROOT


def test_daily_limit_counts_every_call_and_then_refuses(tmp_path):
    conn = init_db(tmp_path / "a.db")
    p = DailyLimitedProvider(MockProvider(), conn, limit=2)
    p.generate("s", "Question: hi")
    "".join(p.stream("s", "Question: hi"))
    assert ai_calls_today(conn) == 2 and p.remaining() == 0
    with pytest.raises(LLMError) as e:
        p.generate("s", "Question: hi")
    assert e.value.code == "DEMO_LIMIT" and "Search" in e.value.message
    # Yesterday's calls do not count against today.
    conn.execute("UPDATE events SET created_at = datetime('now', '-1 day')")
    conn.commit()
    assert p.remaining() == 2


def test_access_code_comparison():
    assert access_code_ok(" open-sesame ", "open-sesame")
    assert not access_code_ok("wrong", "open-sesame")
    assert not access_code_ok("", "")


def test_samples_are_seeded_once_into_their_own_collection():
    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    docs = DocumentService(conn, s)
    assert seed_samples(conn, docs) == 6
    assert seed_samples(conn, docs) == 0  # library not empty any more
    names = {d.collection_name for d in docs.list_documents()}
    assert names == {"Sample documents"}


def test_app_asks_for_the_access_code_first(monkeypatch):
    monkeypatch.setenv("KP_ACCESS_CODE", "open-sesame")
    get_settings.cache_clear()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.text_input[0].label == "Access code"
    assert not at.sidebar.markdown or "AI:" not in " ".join(m.value for m in at.sidebar.markdown)
    at.text_input[0].input("open-sesame")
    at.button[0].click().run()
    assert not at.exception
    assert any("AI:" in m.value for m in at.sidebar.markdown)


def test_demo_mode_shows_notice_and_remaining_requests(monkeypatch):
    monkeypatch.setenv("KP_DEMO_MODE", "true")
    monkeypatch.setenv("KP_DAILY_AI_LIMIT", "40")
    get_settings.cache_clear()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("Public demo" in i.value for i in at.info)
    assert any("AI requests left today: 40 of 40" in c.value for c in at.sidebar.caption)


def test_streamlit_cloud_secrets_become_settings(monkeypatch):
    import knowledgepilot.ui.state as state

    monkeypatch.delenv("KP_DAILY_AI_LIMIT", raising=False)
    monkeypatch.delenv("KP_DEMO_MODE", raising=False)
    monkeypatch.setenv("KP_SEED_SAMPLES", "false")
    fake = {
        "KP_DAILY_AI_LIMIT": "7",
        "KP_DEMO_MODE": True,
        "KP_SEED_SAMPLES": "true",  # already set in the environment: env wins
        "other": {"ignored": "x"},
        "lower_case": "x",
    }
    monkeypatch.setattr(state, "_read_streamlit_secrets", lambda: fake)
    get_settings.cache_clear()
    state.apply_streamlit_secrets()
    s = get_settings()
    assert s.daily_ai_limit == 7 and s.demo_mode is True and s.seed_samples is False
    import os

    assert "lower_case" not in os.environ
    monkeypatch.delenv("KP_DAILY_AI_LIMIT")
    monkeypatch.delenv("KP_DEMO_MODE")
    get_settings.cache_clear()


def test_no_secrets_file_changes_nothing():
    from knowledgepilot.ui.state import copy_secrets_to_env

    env: dict = {}
    assert copy_secrets_to_env({}, env) is False and env == {}


def test_secrets_edited_while_running_refresh_settings(monkeypatch):
    """Streamlit puts secrets into the environment itself; settings cached before the
    secrets were saved must still be refreshed (bug seen on Streamlit Cloud)."""
    import knowledgepilot.ui.state as state

    monkeypatch.delenv("KP_DAILY_AI_LIMIT", raising=False)
    monkeypatch.setattr(state, "_read_streamlit_secrets", lambda: {})
    get_settings.cache_clear()
    state.apply_streamlit_secrets()
    assert get_settings().daily_ai_limit == 0  # cached without secrets

    monkeypatch.setenv("KP_DAILY_AI_LIMIT", "40")  # what Streamlit does on save
    monkeypatch.setattr(state, "_read_streamlit_secrets", lambda: {"KP_DAILY_AI_LIMIT": "40"})
    state.apply_streamlit_secrets()
    assert get_settings().daily_ai_limit == 40
    monkeypatch.delenv("KP_DAILY_AI_LIMIT")
    get_settings.cache_clear()
