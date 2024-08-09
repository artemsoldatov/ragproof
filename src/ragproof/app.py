import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ragproof.db import dispose_db, get_session, init_db
from ragproof.deps import get_embedder
from ragproof.models import Chunk, Corpus
from ragproof.providers.embeddings import EmbeddingProvider
from ragproof.retrieval import ingest_document
from ragproof.schemas import (
    CorpusCreated,
    CreateCorpus,
    DocumentIngested,
    IngestDocument,
)

SessionDep = Annotated[AsyncSession, Depends(get_session)]
EmbedderDep = Annotated[EmbeddingProvider, Depends(get_embedder)]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    await init_db()
    yield
    await dispose_db()


def create_app() -> FastAPI:
    app = FastAPI(
        title="ragproof",
        description="Retrieval-graded QA: hybrid search, reranking and guardrails",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health(session: SessionDep) -> dict[str, str]:
        try:
            await session.execute(text("SELECT 1"))
        except Exception as exc:
            raise HTTPException(status_code=503, detail="db down") from exc
        return {"status": "ok", "db": "up"}

    @app.post("/corpora", status_code=201)
    async def create_corpus(body: CreateCorpus, session: SessionDep) -> CorpusCreated:
        corpus = Corpus(name=body.name)
        session.add(corpus)
        await session.commit()
        return CorpusCreated(id=corpus.id)

    @app.post("/corpora/{corpus_id}/documents", status_code=201)
    async def ingest(
        corpus_id: uuid.UUID,
        body: IngestDocument,
        session: SessionDep,
        embedder: EmbedderDep,
    ) -> DocumentIngested:
        corpus = (
            await session.execute(select(Corpus).where(Corpus.id == corpus_id))
        ).scalar_one_or_none()
        if corpus is None:
            raise HTTPException(status_code=404, detail="corpus not found")
        document = await ingest_document(session, corpus_id, body.source, body.text, embedder)
        count = await session.scalar(
            select(func.count()).select_from(Chunk).where(Chunk.document_id == document.id)
        )
        return DocumentIngested(document_id=document.id, chunks=count or 0)

    return app


app = create_app()
