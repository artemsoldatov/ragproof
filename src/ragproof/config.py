from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["fake", "openai"]


class Settings(BaseSettings):
    """Validated at import time; the app refuses to start on a broken env."""

    database_url: str = "postgresql+asyncpg://ragproof:ragproof@localhost:55436/ragproof"

    embedding_provider: Provider = "fake"
    rerank_provider: Provider = "fake"
    llm_provider: Provider = "fake"

    # the vector column is fixed at this size; a real embedder must be configured
    # to emit the same dimension (text-embedding-3-* support a `dimensions` arg)
    embedding_dim: int = 256

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"

    rrf_k: int = 60
    top_k_retrieve: int = 20
    top_k_rerank: int = 5
    # ANN always returns neighbours; below this rerank score we treat retrieval
    # as "nothing relevant" and refuse instead of answering from noise
    min_relevance_score: float = 0.05
    faithfulness_min: float = 0.9

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
