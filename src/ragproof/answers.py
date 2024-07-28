import uuid
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from ragproof.config import Settings
from ragproof.guardrails import detect_injection
from ragproof.providers.embeddings import EmbeddingProvider
from ragproof.providers.llm import LlmProvider
from ragproof.providers.reranker import Reranker
from ragproof.retrieval import hybrid_search


@dataclass(frozen=True)
class Citation:
    chunk_id: uuid.UUID
    snippet: str


@dataclass(frozen=True)
class AnswerOutcome:
    answer: str
    refused: bool
    grounded: bool
    reason: str | None = None
    citations: list[Citation] = field(default_factory=list)


class AnswerService:
    """Grounded question answering with guardrails at both ends: an injection
    filter on the way in, and a faithfulness check on the way out — an answer
    that isn't supported by the retrieved context is refused, not returned."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        reranker: Reranker,
        llm: LlmProvider,
        settings: Settings,
    ) -> None:
        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self._settings = settings

    async def answer(
        self, session: AsyncSession, corpus_id: uuid.UUID, question: str
    ) -> AnswerOutcome:
        if detect_injection(question):
            return AnswerOutcome(
                answer="", refused=True, grounded=False, reason="prompt injection detected"
            )

        hits = await hybrid_search(
            session, corpus_id, question, self._embedder, self._reranker, self._settings
        )
        # keep only confidently-relevant hits — ANN returns neighbours even for
        # an off-topic question, and answering from those is how RAG hallucinates
        hits = [h for h in hits if h.score >= self._settings.min_relevance_score]
        if not hits:
            return AnswerOutcome(
                answer="", refused=True, grounded=False, reason="no grounded context found"
            )

        contexts = [h.content for h in hits]
        text = await self._llm.answer(question, contexts)

        grounded = await self._llm.judge_faithful(text, contexts)
        if not grounded:
            return AnswerOutcome(
                answer="",
                refused=True,
                grounded=False,
                reason="answer failed the faithfulness check",
            )

        citations = [Citation(chunk_id=h.id, snippet=h.content[:160]) for h in hits]
        return AnswerOutcome(answer=text, refused=False, grounded=True, citations=citations)
