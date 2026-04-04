from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from model.load_model import get_model
from retrieval.faiss_index import RetrievalResult, get_retriever
from utils.preprocessing import is_empty_input

FALLBACK_REPLY = "I'm sorry, I don't have that information."
EMPTY_REPLY = "Please type a question."


@dataclass
class AssistantResponse:
    answer: str
    retrieved_context: str
    top_score: float | None


class BankingRAGAssistant:
    def __init__(self) -> None:
        self.model = get_model()
        self.retriever = get_retriever()

    def answer(self, query: str, history: Sequence[dict] | None = None, top_k: int = 4, min_score: float | None = None) -> AssistantResponse:
        if is_empty_input(query):
            return AssistantResponse(answer=EMPTY_REPLY, retrieved_context="", top_score=None)

        results = self.retriever.search(query, history=history, top_k=top_k)
        threshold = min_score if min_score is not None else self.retriever.min_score
        if not results or results[0].score < threshold:
            return AssistantResponse(answer=FALLBACK_REPLY, retrieved_context="", top_score=results[0].score if results else None)

        context = self.retriever.build_context(results)
        answer = self.model.generate(context=context, question=query)
        if not answer:
            answer = FALLBACK_REPLY
        return AssistantResponse(answer=answer, retrieved_context=context, top_score=results[0].score)


_assistant: BankingRAGAssistant | None = None


def get_assistant() -> BankingRAGAssistant:
    global _assistant
    if _assistant is None:
        _assistant = BankingRAGAssistant()
    return _assistant


def reset_assistant() -> None:
    global _assistant
    _assistant = None


def generate_answer(query: str, history: Sequence[dict] | None = None, top_k: int = 4, min_score: float | None = None) -> str:
    assistant = get_assistant()
    return assistant.answer(query, history=history, top_k=top_k, min_score=min_score).answer
