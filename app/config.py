"""Environment-based application settings."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Models
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Persistence
    index_dir: str = "data/index"

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 80

    # Retrieval / generation
    top_k: int = 4
    max_context_chars: int = 6000


@lru_cache
def get_settings() -> Settings:
    return Settings()
