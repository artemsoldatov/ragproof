from typing import Protocol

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


def build_embedder(settings: Settings) -> EmbeddingProvider:
    return FakeEmbedder(settings.embedding_dim)
