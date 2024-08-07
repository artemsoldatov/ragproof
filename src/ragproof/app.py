from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Annotated

from fastapi import Depends

from ragproof.db import dispose_db, get_session, init_db
from ragproof.models import Corpus
from ragproof.schemas import CorpusCreated, CreateCorpus

SessionDep = Annotated[AsyncSession, Depends(get_session)]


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

    return app


app = create_app()
