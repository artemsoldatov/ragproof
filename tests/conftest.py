import os
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from testcontainers.postgres import PostgresContainer


@pytest.fixture(scope="session")
def _postgres() -> Iterator[PostgresContainer]:
    with PostgresContainer("pgvector/pgvector:pg16", driver="asyncpg") as pg:
        os.environ["DATABASE_URL"] = pg.get_connection_url()
        from ragproof.config import get_settings

        get_settings.cache_clear()
        yield pg


@pytest_asyncio.fixture
async def _ready(_postgres: PostgresContainer) -> AsyncIterator[None]:
    # the async engine binds to the running loop; pytest-asyncio gives each test
    # a fresh loop, so build and dispose the engine per test
    from ragproof.db import dispose_db, init_db

    await init_db()
    yield
    await dispose_db()


@pytest_asyncio.fixture
async def session(_ready: None) -> AsyncIterator[AsyncSession]:
    from ragproof.db import get_sessionmaker

    async with get_sessionmaker()() as s:
        yield s


@pytest_asyncio.fixture
async def client(_ready: None) -> AsyncIterator[AsyncClient]:
    from ragproof.app import create_app

    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
