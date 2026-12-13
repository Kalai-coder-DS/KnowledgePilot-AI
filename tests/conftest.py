import pytest

from knowledgepilot.config import get_settings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Every test gets its own data folder and the offline mock provider."""
    monkeypatch.setenv("KP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("KP_LLM_PROVIDER", "mock")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
