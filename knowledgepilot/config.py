"""Typed application settings.

Values come from environment variables or a local ``.env`` file (never committed).
Secrets are held as ``SecretStr`` so they are not printed by accident.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["gemini", "anthropic", "openai", "mock"]
RetrievalStrategy = Literal["similarity", "mmr", "rerank"]

_KEY_ENV_BY_PROVIDER = {
    "gemini": "gemini_api_key",
    "anthropic": "anthropic_api_key",
    "openai": "openai_api_key",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: LLMProviderName = Field("gemini", alias="KP_LLM_PROVIDER")
    llm_model: str = Field("gemini-3.8-flash", alias="KP_LLM_MODEL")
    # Comma-separated backup models, tried in order when the main one is busy or out of quota.
    llm_fallback_models: str = Field(
        "gemini-3.6-flash,gemini-3.5-flash", alias="KP_LLM_FALLBACK_MODELS"
    )
    llm_timeout_s: int = Field(60, ge=5, le=600, alias="KP_LLM_TIMEOUT_S")
    gemini_api_key: SecretStr | None = Field(None, alias="GEMINI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(None, alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(None, alias="OPENAI_API_KEY")

    # Embeddings
    embedding_model: str = Field("BAAI/bge-small-en-v1.5", alias="KP_EMBEDDING_MODEL")

    # Storage
    data_dir: Path = Field(Path("data"), alias="KP_DATA_DIR")

    # Limits
    max_file_mb: int = Field(50, ge=1, le=500, alias="KP_MAX_FILE_MB")
    max_pages: int = Field(1000, ge=1, alias="KP_MAX_PAGES")
    max_documents: int = Field(200, ge=1, alias="KP_MAX_DOCUMENTS")
    max_files_per_upload: int = Field(20, ge=1, alias="KP_MAX_FILES_PER_UPLOAD")

    # RAG defaults
    chunk_size: int = Field(800, ge=200, le=4000, alias="KP_CHUNK_SIZE")
    chunk_overlap: int = Field(150, ge=0, le=1000, alias="KP_CHUNK_OVERLAP")
    retrieval_candidates: int = Field(20, ge=1, le=100, alias="KP_RETRIEVAL_CANDIDATES")
    top_k: int = Field(5, ge=1, le=20, alias="KP_TOP_K")
    similarity_threshold: float = Field(0.45, ge=0.0, le=1.0, alias="KP_SIMILARITY_THRESHOLD")
    retrieval_strategy: RetrievalStrategy = Field("similarity", alias="KP_RETRIEVAL_STRATEGY")
    mmr_lambda: float = Field(0.7, ge=0.0, le=1.0, alias="KP_MMR_LAMBDA")
    reranker_model: str = Field("cross-encoder/ms-marco-MiniLM-L-6-v2", alias="KP_RERANKER_MODEL")
    conversation_turns: int = Field(3, ge=0, le=6, alias="KP_CONVERSATION_TURNS")
    max_context_chars: int = Field(12000, ge=2000, le=60000, alias="KP_MAX_CONTEXT_CHARS")

    # Public demo safeguards (see docs/deployment.md). All off by default.
    demo_mode: bool = Field(False, alias="KP_DEMO_MODE")
    access_code: SecretStr | None = Field(None, alias="KP_ACCESS_CODE")
    daily_ai_limit: int = Field(0, ge=0, le=100_000, alias="KP_DAILY_AI_LIMIT")
    seed_samples: bool = Field(False, alias="KP_SEED_SAMPLES")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field("INFO", alias="KP_LOG_LEVEL")

    @model_validator(mode="after")
    def _check_ranges(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("KP_CHUNK_OVERLAP must be smaller than KP_CHUNK_SIZE")
        if self.top_k > self.retrieval_candidates:
            raise ValueError("KP_TOP_K cannot be larger than KP_RETRIEVAL_CANDIDATES")
        return self

    # Derived paths
    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024

    @property
    def fallback_models(self) -> tuple[str, ...]:
        return tuple(m.strip() for m in self.llm_fallback_models.split(",") if m.strip())

    def llm_key_configured(self) -> bool:
        """True when the selected provider has a non-empty key (or needs none)."""
        if self.llm_provider == "mock":
            return True
        secret: SecretStr | None = getattr(self, _KEY_ENV_BY_PROVIDER[self.llm_provider])
        return bool(secret and secret.get_secret_value().strip())

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.chroma_dir, self.uploads_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
