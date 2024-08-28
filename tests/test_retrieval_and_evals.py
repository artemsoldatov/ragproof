import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from ragproof.config import get_settings
from ragproof.deps import get_answer_service
from ragproof.evals.runner import run_evals, seed_corpus
from ragproof.models import Corpus
from ragproof.providers.embeddings import build_embedder
from ragproof.providers.reranker import build_reranker
from ragproof.retrieval import hybrid_search, ingest_document


async def test_hybrid_search_finds_the_relevant_chunk(session: AsyncSession) -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)

    corpus = Corpus(name="t")
    session.add(corpus)
    await session.commit()
    await ingest_document(
        session,
        corpus.id,
        "regions.md",
        "Aurora Cloud runs in five regions. The default region is eu-central.",
        embedder,
    )
    await ingest_document(
        session,
        corpus.id,
        "backups.md",
        "Backups run every night at 02:00 UTC and are kept for 30 days.",
        embedder,
    )

    hits = await hybrid_search(
        session, corpus.id, "what is the default region", embedder, reranker, settings
    )
    assert hits
    assert "eu-central" in hits[0].content


async def test_eval_gate_passes_on_the_golden_set(session: AsyncSession) -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    service = get_answer_service()

    corpus_id = await seed_corpus(session, embedder)
    report = await run_evals(session, corpus_id, service, embedder, reranker, settings)

    assert report.recall_at_k >= 0.9
    assert report.mrr >= 0.7
    assert report.faithfulness >= settings.faithfulness_min
    assert report.passes(settings)


async def test_isolated_corpora_do_not_leak(session: AsyncSession) -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)

    a = Corpus(name="a")
    b = Corpus(name="b")
    session.add_all([a, b])
    await session.commit()
    await ingest_document(session, a.id, "a.md", "Alpha facts about widgets.", embedder)
    await ingest_document(session, b.id, "b.md", "Beta facts about gadgets.", embedder)

    hits = await hybrid_search(session, a.id, "widgets", embedder, reranker, settings)
    assert all("gadgets" not in h.content for h in hits)
    # a query scoped to an empty/unrelated corpus returns nothing relevant
    empty = uuid.uuid4()
    assert await hybrid_search(session, empty, "widgets", embedder, reranker, settings) == []
