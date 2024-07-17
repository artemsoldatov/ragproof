import re
import uuid
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ragproof.config import Settings
from ragproof.models import Chunk, Document
from ragproof.providers.embeddings import EmbeddingProvider
from ragproof.providers.reranker import Reranker

_SENTENCE = re.compile(r"[^.!?]+[.!?]?")


def chunk_text(text: str, target_chars: int = 400) -> list[str]:
    """Sentence-aware chunking: pack whole sentences up to a target size so a
    chunk never splits mid-sentence."""
    sentences = [s.strip() for s in _SENTENCE.findall(text) if s.strip()]
    chunks: list[str] = []
    buf = ""
    for sentence in sentences:
        if buf and len(buf) + len(sentence) + 1 > target_chars:
            chunks.append(buf)
            buf = sentence
        else:
            buf = f"{buf} {sentence}".strip()
    if buf:
        chunks.append(buf)
    return chunks


@dataclass(frozen=True)
class RetrievedChunk:
    id: uuid.UUID
    content: str
    score: float


async def ingest_document(
    session: AsyncSession,
    corpus_id: uuid.UUID,
    source: str,
    text: str,
    embedder: EmbeddingProvider,
) -> Document:
    document = Document(corpus_id=corpus_id, source=source)
    session.add(document)
    await session.flush()

    pieces = chunk_text(text)
    vectors = await embedder.embed(pieces) if pieces else []
    for ordinal, (piece, vector) in enumerate(zip(pieces, vectors, strict=True)):
        session.add(
            Chunk(
                document_id=document.id,
                corpus_id=corpus_id,
                ordinal=ordinal,
                content=piece,
                embedding=vector,
            )
        )
    await session.commit()
    return document


async def _vector_search(
    session: AsyncSession, corpus_id: uuid.UUID, query_vec: list[float], k: int
) -> list[tuple[uuid.UUID, str]]:
    stmt = (
        select(Chunk.id, Chunk.content)
        .where(Chunk.corpus_id == corpus_id)
        .order_by(Chunk.embedding.cosine_distance(query_vec))
        .limit(k)
    )
    return [(row.id, row.content) for row in (await session.execute(stmt)).all()]


async def _lexical_search(
    session: AsyncSession, corpus_id: uuid.UUID, query: str, k: int
) -> list[tuple[uuid.UUID, str]]:
    tsv = func.to_tsvector("english", Chunk.content)
    tsq = func.plainto_tsquery("english", query)
    stmt = (
        select(Chunk.id, Chunk.content)
        .where(Chunk.corpus_id == corpus_id, tsv.op("@@")(tsq))
        .order_by(func.ts_rank(tsv, tsq).desc())
        .limit(k)
    )
    return [(row.id, row.content) for row in (await session.execute(stmt)).all()]


def reciprocal_rank_fusion(
    ranked_lists: list[list[uuid.UUID]], k: int
) -> dict[uuid.UUID, float]:
    """RRF: an item's score is the sum of 1/(k + rank) across the lists it
    appears in. Combines vector and lexical rankings without tuning weights."""
    scores: dict[uuid.UUID, float] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


async def hybrid_search(
    session: AsyncSession,
    corpus_id: uuid.UUID,
    query: str,
    embedder: EmbeddingProvider,
    reranker: Reranker,
    settings: Settings,
) -> list[RetrievedChunk]:
    query_vec = (await embedder.embed([query]))[0]
    vector_hits = await _vector_search(session, corpus_id, query_vec, settings.top_k_retrieve)
    lexical_hits = await _lexical_search(session, corpus_id, query, settings.top_k_retrieve)

    content: dict[uuid.UUID, str] = {cid: text for cid, text in vector_hits + lexical_hits}
    fused = reciprocal_rank_fusion(
        [[cid for cid, _ in vector_hits], [cid for cid, _ in lexical_hits]],
        settings.rrf_k,
    )
    candidates = sorted(fused, key=lambda cid: fused[cid], reverse=True)[: settings.top_k_retrieve]
    if not candidates:
        return []

    # second stage: rerank the fused candidates and keep the top few
    docs = [content[cid] for cid in candidates]
    rerank_scores = await reranker.scores(query, docs)
    ranked = sorted(zip(candidates, rerank_scores, strict=True), key=lambda p: p[1], reverse=True)
    return [
        RetrievedChunk(id=cid, content=content[cid], score=score)
        for cid, score in ranked[: settings.top_k_rerank]
    ]
