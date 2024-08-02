import uuid

from pydantic import BaseModel, Field


class CreateCorpus(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class CorpusCreated(BaseModel):
    id: uuid.UUID


class IngestDocument(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1)


class DocumentIngested(BaseModel):
    document_id: uuid.UUID
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class CitationOut(BaseModel):
    chunk_id: uuid.UUID
    snippet: str


class AnswerResponse(BaseModel):
    answer: str
    refused: bool
    grounded: bool
    reason: str | None = None
    citations: list[CitationOut] = []
