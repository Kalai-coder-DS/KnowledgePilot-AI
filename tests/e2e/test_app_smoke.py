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
