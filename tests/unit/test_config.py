import pytest
from pydantic import ValidationError

from knowledgepilot.config import Settings, get_settings


def test_defaults_match_phase1_design(monkeypatch):
    for var in ("KP_CHUNK_SIZE", "KP_CHUNK_OVERLAP", "KP_TOP_K", "KP_EMBEDDING_MODEL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.chunk_size == 800
    assert s.chunk_overlap == 150
    assert s.top_k == 5
    assert s.retrieval_candidates == 20
    assert s.similarity_threshold == pytest.approx(0.45)
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"


def test_overlap_must_be_smaller_than_chunk(monkeypatch):
    monkeypatch.setenv("KP_CHUNK_SIZE", "400")
    monkeypatch.setenv("KP_CHUNK_OVERLAP", "400")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_top_k_cannot_exceed_candidates(monkeypatch):
    monkeypatch.setenv("KP_TOP_K", "10")
    monkeypatch.setenv("KP_RETRIEVAL_CANDIDATES", "5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_key_is_secret_and_detected(monkeypatch):
    monkeypatch.setenv("KP_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-real-key")
    s = Settings(_env_file=None)
    assert s.llm_key_configured()
    assert "test-not-a-real-key" not in repr(s)
    assert "test-not-a-real-key" not in str(s.gemini_api_key)


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.setenv("KP_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert not Settings(_env_file=None).llm_key_configured()


def test_mock_provider_needs_no_key():
    assert get_settings().llm_key_configured()


def test_ensure_dirs_creates_data_folders():
    s = get_settings()
    s.ensure_dirs()
    assert s.uploads_dir.is_dir() and s.chroma_dir.is_dir()
