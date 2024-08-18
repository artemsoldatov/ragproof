import asyncio
import sys

from ragproof.config import get_settings
from ragproof.db import dispose_db, get_sessionmaker, init_db
from ragproof.deps import get_answer_service
from ragproof.evals.runner import run_evals, seed_corpus
from ragproof.providers.embeddings import build_embedder
from ragproof.providers.reranker import build_reranker


async def main() -> int:
    settings = get_settings()
    await init_db()
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)
    service = get_answer_service()

    async with get_sessionmaker()() as session:
        corpus_id = await seed_corpus(session, embedder)
        report = await run_evals(session, corpus_id, service, embedder, reranker, settings)

    await dispose_db()

    print(f"provider: {settings.llm_provider} | {report.n} golden questions")
    print(f"recall@{settings.top_k_rerank}: {report.recall_at_k:.0%} (gate 90%)")
    print(f"MRR:        {report.mrr:.3f} (gate 0.70)")
    print(f"faithful:   {report.faithfulness:.0%} (gate {settings.faithfulness_min:.0%})")

    if report.passes(settings):
        print("eval gate passed")
        return 0
    print("eval gate FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
