import re
from typing import Protocol

import httpx

from ragproof.config import Settings
from ragproof.providers.text import token_overlap, tokenize

_SENTENCE = re.compile(r"[^.!?]+[.!?]?")


class LlmProvider(Protocol):
    async def answer(self, question: str, contexts: list[str]) -> str: ...

    async def judge_faithful(self, answer: str, contexts: list[str]) -> bool: ...


class FakeLlm:
    """Deterministic, grounded-by-construction generator. It answers with the
    context sentence most relevant to the question, so evals are reproducible and
    the faithfulness judge is meaningful (the answer is always drawn from
    context)."""

    async def answer(self, question: str, contexts: list[str]) -> str:
        sentences: list[str] = [
            s.strip() for ctx in contexts for s in _SENTENCE.findall(ctx) if s.strip()
        ]
        if not sentences:
            return "I don't have enough grounded context to answer that."
        return max(sentences, key=lambda s: token_overlap(question, s))

    async def judge_faithful(self, answer: str, contexts: list[str]) -> bool:
        context_tokens = {t for ctx in contexts for t in tokenize(ctx)}
        answer_tokens = [t for t in tokenize(answer) if len(t) > 3]
        if not answer_tokens:
            return True
        unsupported = [t for t in answer_tokens if t not in context_tokens]
        # faithful if almost every significant word is grounded in the context
        return len(unsupported) / len(answer_tokens) <= 0.1


class OpenAILlm:
    def __init__(self, base_url: str, api_key: str | None, model: str) -> None:
        self._url = f"{base_url}/chat/completions"
        self._api_key = api_key
        self._model = model

    async def _chat(self, system: str, user: str) -> str:
        headers = {"authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                self._url,
                headers=headers,
                json={
                    "model": self._model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        content: str = data["choices"][0]["message"]["content"]
        return content

    async def answer(self, question: str, contexts: list[str]) -> str:
        joined = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts))
        return await self._chat(
            "Answer only from the numbered context. If it is not there, say you cannot answer.",
            f"Context:\n{joined}\n\nQuestion: {question}",
        )

    async def judge_faithful(self, answer: str, contexts: list[str]) -> bool:
        joined = "\n\n".join(contexts)
        verdict = await self._chat(
            "Reply with exactly 'yes' if every claim in the answer is supported by the "
            "context, otherwise 'no'.",
            f"Context:\n{joined}\n\nAnswer: {answer}",
        )
        return verdict.strip().lower().startswith("yes")


def build_llm(settings: Settings) -> LlmProvider:
    if settings.llm_provider == "openai":
        return OpenAILlm(settings.openai_base_url, settings.openai_api_key, settings.llm_model)
    return FakeLlm()
