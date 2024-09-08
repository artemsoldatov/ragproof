# ragproof

Retrieval-graded question answering: a FastAPI service that answers questions over your own documents with hybrid search and reranking, refuses to answer when retrieval isn't confident or the answer isn't grounded, and gates CI on measured retrieval and faithfulness metrics, so a regression in RAG quality fails the build instead of shipping quietly.

Everything runs offline by default. The embedder, reranker and LLM all have deterministic fake implementations, so pytest and the eval gate need no API keys at all. Point the providers at a real /v1 endpoint when you want to run against a live model.

## How it answers a question

Search is hybrid: a vector search over pgvector and a lexical search over Postgres full-text search get fused with Reciprocal Rank Fusion, then reranked by a cross-encoder stage over the fused candidates.

Instead of hallucinating, it refuses. A relevance threshold on the rerank score blocks answers when nothing retrieved looks close enough to the question, and an LLM acting as judge checks that the answer is actually grounded in what was retrieved before it goes out. There's also an injection filter that blocks prompt injection in the question itself before it ever reaches the LLM.

Quality is checked in CI, not just eyeballed: recall@k, MRR and faithfulness get measured against a golden set on every push, with thresholds that fail the build if they slip.

With the deterministic fake providers over 8 golden questions, the current numbers are recall@5 at 100% against a 90% gate, MRR at 0.917 against a 0.70 gate, and faithfulness at 100% against a 90% gate. Run python -m ragproof.evals to see it yourself; the same harness measures a real model once you set LLM_PROVIDER.

## Stack

FastAPI, Pydantic v2, async SQLAlchemy 2.0, PostgreSQL 16 with pgvector, prometheus-client for metrics, pytest with Testcontainers, ruff and mypy in strict mode, uv for dependency management, GitHub Actions for CI.

## Running it

```bash
docker compose up -d          # Postgres 16 + pgvector (55436)
uv sync
cp .env.example .env
uv run fastapi dev src/ragproof/app.py   # API on :8000, /health /metrics
uv run pytest                 # unit + integration (Testcontainers)
uv run python -m ragproof.evals          # the eval gate, printed
uv run ruff check && uv run mypy         # lint + types
```

A quick tour: POST /corpora with a name creates a corpus and returns its id. POST /corpora/{id}/documents with a source and text ingests and chunks a document. POST /corpora/{id}/ask with a question returns the answer, whether it's grounded, whether it refused and why, and the citations behind it.

## Providers

Each provider (embeddings, reranker, llm) is an interface with a deterministic fake for offline use and an openai-compatible real implementation. The fake embedder is a hashing vectorizer where shared tokens land close together; the real one calls /v1/embeddings with a dimensions argument matching the 256-d column. The fake reranker scores by content-word overlap as a cross-encoder stand-in; the real one is a Cohere-style /rerank call. The fake LLM answers with the most relevant context sentence and judges its own faithfulness by checking grounding; the real one calls /v1/chat/completions.
