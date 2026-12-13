import pytest

from knowledgepilot.config import get_settings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Every test gets its own data folder, the mock LLM and the offline embedder."""
    monkeypatch.setenv("KP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KP_LLM_PROVIDER", "mock")
    # Offline word-hashing embedder: tests never download the real model.
    monkeypatch.setenv("KP_EMBEDDING_MODEL", "hashing-test")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
