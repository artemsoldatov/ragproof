import re
import uuid
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from ragproof.models import Chunk, Document
from ragproof.providers.embeddings import EmbeddingProvider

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
