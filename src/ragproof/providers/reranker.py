from typing import Protocol

from ragproof.providers.text import token_overlap


class Reranker(Protocol):
    async def scores(self, query: str, docs: list[str]) -> list[float]: ...


class FakeReranker:
    """Deterministic cross-encoder stand-in: scores a query/doc pair by token
    overlap. Reorders first-stage results the way a real reranker would, without
    a model."""

    async def scores(self, query: str, docs: list[str]) -> list[float]:
        return [token_overlap(query, d) for d in docs]


def build_reranker() -> Reranker:
    return FakeReranker()
