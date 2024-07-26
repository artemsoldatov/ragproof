import re
from typing import Protocol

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


def build_llm() -> LlmProvider:
    return FakeLlm()
