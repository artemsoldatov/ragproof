import uuid
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from ragproof.answers import AnswerService
from ragproof.config import Settings
from ragproof.evals.golden import DOCUMENTS, QUESTIONS
from ragproof.models import Corpus
from ragproof.providers.embeddings import EmbeddingProvider
from ragproof.providers.reranker import Reranker
from ragproof.retrieval import hybrid_search, ingest_document


@dataclass(frozen=True)
class EvalReport:
    n: int
    recall_at_k: float
    mrr: float
    faithfulness: float

    def passes(self, settings: Settings) -> bool:
        return (
            self.recall_at_k >= 0.9
            and self.mrr >= 0.7
            and self.faithfulness >= settings.faithfulness_min
        )


async def seed_corpus(
    session: AsyncSession, embedder: EmbeddingProvider
) -> uuid.UUID:
    corpus = Corpus(name="eval")
    session.add(corpus)
    await session.commit()
    for source, text in DOCUMENTS:
        await ingest_document(session, corpus.id, source, text, embedder)
    return corpus.id


async def run_evals(
    session: AsyncSession,
    corpus_id: uuid.UUID,
    service: AnswerService,
    embedder: EmbeddingProvider,
    reranker: Reranker,
    settings: Settings,
) -> EvalReport:
    recall_hits = 0
    reciprocal_ranks = 0.0
    faithful = 0

    for gq in QUESTIONS:
        hits = await hybrid_search(
            session, corpus_id, gq.question, embedder, reranker, settings
        )
        ranks = [i for i, h in enumerate(hits) if gq.expected.lower() in h.content.lower()]
        if ranks:
            recall_hits += 1
            reciprocal_ranks += 1.0 / (ranks[0] + 1)

        outcome = await service.answer(session, corpus_id, gq.question)
        if not outcome.refused and outcome.grounded:
            faithful += 1

    n = len(QUESTIONS)
    return EvalReport(
        n=n,
        recall_at_k=recall_hits / n,
        mrr=reciprocal_ranks / n,
        faithfulness=faithful / n,
    )
