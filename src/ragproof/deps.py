from functools import lru_cache

from ragproof.answers import AnswerService
from ragproof.config import get_settings
from ragproof.providers.embeddings import EmbeddingProvider, build_embedder
from ragproof.providers.llm import build_llm
from ragproof.providers.reranker import build_reranker


@lru_cache
def get_embedder() -> EmbeddingProvider:
    return build_embedder(get_settings())


@lru_cache
def get_answer_service() -> AnswerService:
    settings = get_settings()
    return AnswerService(
        build_embedder(settings),
        build_reranker(settings),
        build_llm(settings),
        settings,
    )
