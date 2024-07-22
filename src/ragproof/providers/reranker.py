from typing import Protocol

import httpx

from ragproof.config import Settings
from ragproof.providers.text import token_overlap


class Reranker(Protocol):
    async def scores(self, query: str, docs: list[str]) -> list[float]: ...


class FakeReranker:
    """Deterministic cross-encoder stand-in: scores a query/doc pair by token
    overlap. Reorders first-stage results the way a real reranker would, without
    a model."""

    async def scores(self, query: str, docs: list[str]) -> list[float]:
        return [token_overlap(query, d) for d in docs]


class CohereReranker:
    def __init__(self, base_url: str, api_key: str | None, model: str) -> None:
        self._url = f"{base_url}/rerank"
        self._api_key = api_key
        self._model = model

    async def scores(self, query: str, docs: list[str]) -> list[float]:
        headers = {"authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                self._url,
                headers=headers,
                json={"model": self._model, "query": query, "documents": docs},
            )
            resp.raise_for_status()
            data = resp.json()
        out = [0.0] * len(docs)
        for row in data["results"]:
            out[row["index"]] = row["relevance_score"]
        return out


def build_reranker(settings: Settings) -> Reranker:
    if settings.rerank_provider == "openai":
        return CohereReranker(settings.openai_base_url, settings.openai_api_key, "rerank")
    return FakeReranker()
