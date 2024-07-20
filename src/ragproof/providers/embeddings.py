from typing import Protocol

import httpx

from ragproof.config import Settings
from ragproof.providers.text import hashing_vector


class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """Deterministic offline embedder (hashing vectorizer)."""

    def __init__(self, dim: int) -> None:
        self._dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [hashing_vector(t, self._dim) for t in texts]


class OpenAIEmbedder:
    def __init__(self, base_url: str, api_key: str | None, model: str, dim: int) -> None:
        self._url = f"{base_url}/embeddings"
        self._api_key = api_key
        self._model = model
        self._dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                self._url,
                headers=headers,
                json={"model": self._model, "input": texts, "dimensions": self._dim},
            )
            resp.raise_for_status()
            data = resp.json()
        return [row["embedding"] for row in data["data"]]


def build_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            settings.openai_base_url,
            settings.openai_api_key,
            settings.embedding_model,
            settings.embedding_dim,
        )
    return FakeEmbedder(settings.embedding_dim)
