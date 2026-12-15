"""Loads every page through Streamlit's AppTest and checks for exceptions."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
PAGES = sorted(p.name for p in (ROOT / "views").glob("*.py"))


def test_app_starts_on_dashboard(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Your workspace is empty" in text
    assert 'kp-kpi-value">0<' in text


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page(f"views/{page}").run()
    assert not at.exception, f"{page} raised {at.exception}"


def _index_policy():
    from knowledgepilot.adapters.embedder import HashingEmbedder
    from knowledgepilot.adapters.vector_store import ChromaVectorStore
    from knowledgepilot.config import get_settings
    from knowledgepilot.db import init_db
    from knowledgepilot.services.documents import DocumentService
    from knowledgepilot.services.indexing import IndexingService
    from knowledgepilot.services.ingestion import IngestionService
    from tests.fixtures.factory import make_pdf

    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    e = HashingEmbedder()
    store = ChromaVectorStore(s.chroma_dir, e.model_name)
    docs = DocumentService(conn, s)
    doc_id = docs.add_upload(
        "policy.pdf", make_pdf(["Employees receive 24 days of annual leave.", "Remote work."])
    ).document_id
    IngestionService(conn, s, store.delete_document, IndexingService(conn, e, store)).process(
        doc_id
    )
    conn.close()


def test_search_page_finds_indexed_passage(monkeypatch):
    _index_policy()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/search.py").run()
    at.text_input[0].input("annual leave days")
    at.button[0].click().run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert 'class="kp-hit"' in html and "<mark>annual</mark>" in html
    assert any(b.label.startswith("Open page") for b in at.button)


def test_ask_page_answers_with_sources(monkeypatch):
    monkeypatch.setenv("KP_SIMILARITY_THRESHOLD", "0.1")
    from knowledgepilot.config import get_settings

    get_settings.cache_clear()
    _index_policy()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/ask.py").run()
    at.chat_input[0].set_value("How many days of annual leave?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Employees receive 24 days of annual leave." in text
    assert "**Sources**" in text
    assert any("Test mode" in i.value for i in at.info)
    assert at.selectbox[0].value is not None  # the new conversation is selected


def test_ask_page_without_key_explains_setup(monkeypatch):
    monkeypatch.setenv("KP_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    from knowledgepilot.config import get_settings

    get_settings.cache_clear()
    _index_policy()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/ask.py").run()
    assert not at.exception
    assert any("GEMINI_API_KEY" in w.value for w in at.warning)
    assert at.chat_input[0].disabled


def test_compare_page_shows_wording_changes(monkeypatch):
    from knowledgepilot.adapters.embedder import HashingEmbedder
    from knowledgepilot.adapters.vector_store import ChromaVectorStore
    from knowledgepilot.config import get_settings
    from knowledgepilot.db import init_db
    from knowledgepilot.services.documents import DocumentService
    from knowledgepilot.services.indexing import IndexingService
    from knowledgepilot.services.ingestion import IngestionService
    from tests.fixtures.factory import make_pdf

    s = get_settings()
    s.ensure_dirs()
    conn = init_db(s.db_path)
    e = HashingEmbedder()
    store = ChromaVectorStore(s.chroma_dir, e.model_name)
    docs = DocumentService(conn, s)
    ing = IngestionService(conn, s, store.delete_document, IndexingService(conn, e, store))
    ids = []
    base = "Employees must request leave through the HR portal ten working days in advance. "
    for name, text in (
        ("v1.pdf", base + "Leave is 20 days."),
        ("v2.pdf", base + "Leave is 24 days."),
    ):
        ids.append(docs.add_upload(name, make_pdf([text])).document_id)
        ing.process(ids[-1])
    conn.close()

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/compare.py").run()
    at.multiselect[0].set_value(ids).run()
    assert not at.exception
    at.button_group[0].set_value("Wording changes").run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert '<del class="kp-del">20</del>' in html and '<ins class="kp-ins">24</ins>' in html


def test_summaries_page_creates_a_summary(monkeypatch):
    _index_policy()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/summaries.py").run()
    next(b for b in at.button if b.label == "Summarise").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Employees receive 24 days of annual leave." in text and "p. 1" in text
    # The settings fold away so the finished summary is in view.
    # The result is shown first and the settings fold away below it.
    assert any(e.label == "Summarise another document or other pages" for e in at.expander)


def test_reports_page_builds_downloads(monkeypatch):
    _index_policy()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/summaries.py").run()
    next(b for b in at.button if b.label == "Summarise").click().run()
    at.switch_page("views/reports.py").run()
    assert not at.exception
    at.multiselect[0].set_value([at.multiselect[0].options[0]]).run()
    at.text_area[0].input("Purpose of this report.")
    next(b for b in at.button if b.label == "Build report").click().run()
    assert not at.exception
    assert any("Report ready" in s.value for s in at.success)
    assert "Purpose of this report." in " ".join(m.value for m in at.markdown)


def test_dashboard_shows_real_usage_after_a_question(monkeypatch):
    monkeypatch.setenv("KP_SIMILARITY_THRESHOLD", "0.1")
    from knowledgepilot.config import get_settings

    get_settings.cache_clear()
    _index_policy()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/ask.py").run()
    at.chat_input[0].set_value("How many days of annual leave?").run()
    at.switch_page("views/dashboard.py").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert 'kp-kpi-value">1<' in text  # one question, one answer
    assert "Answers given" in text and "Answered from documents" in text
    charts = at.get("plotly_chart")
    assert len(charts) >= 3  # questions per day, uploads per day, most used documents
    at.segmented_control[0].set_value("All time").run()
    assert not at.exception


def test_sidebar_shows_ai_status_and_version(monkeypatch):
    from knowledgepilot import __version__

    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    sidebar = " ".join(m.value for m in at.sidebar.markdown)
    assert "AI: test mode" in sidebar and f"v{__version__}" in sidebar


def test_settings_page_shows_backups_but_never_the_key(monkeypatch):
    monkeypatch.setenv("KP_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.secret-test-value")
    monkeypatch.setenv("KP_LLM_FALLBACK_MODELS", "backup-a,backup-b")
    from knowledgepilot.config import get_settings

    get_settings.cache_clear()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/settings.py").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(m.value for m in at.sidebar.markdown)
    assert "backup-a, backup-b" in text and "Set (hidden)" in text
    assert "secret-test-value" not in text


def test_ask_example_question_is_answered(monkeypatch):
    monkeypatch.setenv("KP_SIMILARITY_THRESHOLD", "0.0")
    from knowledgepilot.config import get_settings

    get_settings.cache_clear()
    _index_policy()
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.switch_page("views/ask.py").run()
    pills = at.get("button_group")
    assert pills, "example questions should be offered in an empty conversation"
    pills[0].set_value("What are the main points of these documents?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "What are the main points of these documents?" in text
    assert "**Sources**" in text


def test_theme_choice_is_remembered_between_visits(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.sidebar.toggle[0].set_value(False).run()  # switch to light
    assert not at.exception
    fresh = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert fresh.session_state["kp_theme"] == "light"
    assert fresh.sidebar.toggle[0].value is False
