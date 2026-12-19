from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    storage_backend: str = "local"  # "local" | "pgvector"
    database_url: str = "postgresql://raguser:ragpass@localhost:5432/ragdb"

    cache_backend: str = "memory"  # "memory" | "redis"
    redis_url: str = "redis://localhost:6379/0"
    semantic_cache_threshold: float = 0.92
    semantic_cache_ttl_seconds: int = 3600

    embedding_dim: int = 256
    top_k_retrieval: int = 8
    top_k_final: int = 4
    rrf_k: int = 60
    abstention_score_threshold: float = 0.08

    llm_provider: str = "extractive"  # "extractive" | "ollama" | "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"


def get_settings() -> Settings:
    return Settings()
