from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from embeddings import clean_numbers, normalize_currency
from generator import LLMGenerator
from guardrails import (
    JAILBREAK_BLOCKED_MESSAGE,
    SENSITIVE_BLOCKED_MESSAGE,
    check_empty_query,
    check_similarity_threshold,
    guardrail_check,
    output_filter,
)
from retriever import SmartRetriever


def format_context(chunks) -> str:
    lines = ["Context:"]
    for chunk in chunks:
        question = chunk.get("question", "") if isinstance(chunk, dict) else getattr(chunk, "question", "")
        answer = chunk.get("answer", "") if isinstance(chunk, dict) else getattr(chunk, "answer", "")
        lines.append(f"Q: {question}")
        lines.append(f"A: {answer}")
        lines.append("")
    return "\n".join(lines).strip()


@dataclass
class RagResponse:
    answer: str
    retrieved: list[dict]
    top_score: float | None


def format_response(answer: str) -> str:
    wrapped = answer.strip()
    if wrapped.startswith("Thank you for your question."):
        return wrapped
    return f"Thank you for your question.\n\n{wrapped}\n\nPlease let me know if you need any further assistance."


def _clean_fallback_answer(text: str) -> str:
    cleaned = re.sub(r"(?m)^\s*[-•*]\s*", "", text).replace("\n", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.lstrip("-; ")
    return cleaned


def _render_conversational_exact_answer(answer: str) -> str:
    text = normalize_currency(clean_numbers(_clean_fallback_answer(answer)))
    if not text:
        return "I don't know based on available information."
    parts = [part.strip() for part in re.split(r"[\n;]+", answer) if part.strip()]
    bullet_parts = []
    for part in parts:
        bullet_parts.extend(
            cleaned.strip()
            for cleaned in re.split(r"(?:^|\s)[•\-*]\s+", part)
            if cleaned.strip()
        )
    bullet_parts = [part for part in bullet_parts if part]
    if len(bullet_parts) > 1:
        text = "; ".join(_clean_fallback_answer(part) for part in bullet_parts)
        if text and not text.lower().startswith("it "):
            text = f"It offers {text}"
        return text
    return text


def _dedupe_items(items):
    seen: set[tuple[str, str]] = set()
    deduped = []
    for item in items:
        key = (item.question.strip().lower(), item.answer.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _extract_relevant_answer(answer: str, query: str) -> str:
    cleaned_answer = clean_numbers(normalize_currency(_clean_fallback_answer(answer)))
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    lines = [line.strip(" -•*") for line in re.split(r"[\n]+", answer) if line.strip()]
    if not lines:
        return cleaned_answer

    scored_lines: list[tuple[int, str]] = []
    for line in lines:
        normalized_line = clean_numbers(normalize_currency(line.lower()))
        line_terms = set(re.findall(r"[a-z0-9]+", normalized_line))
        score = len(query_terms & line_terms)
        if score > 0:
            scored_lines.append((score, line))

    if scored_lines:
        scored_lines.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        best_line = scored_lines[0][1]
        return clean_numbers(normalize_currency(_clean_fallback_answer(best_line)))

    if len(lines) == 1:
        return cleaned_answer

    return cleaned_answer


class BankingRAGService:
    def __init__(self) -> None:
        self.retriever = SmartRetriever(top_k=5)
        self.generator = LLMGenerator(Path(__file__).resolve().parent / "model")

    def ask(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.65,
        category_filter: str | None = None,
        session_documents: list[dict] | None = None,
    ) -> RagResponse:
        empty_check = check_empty_query(query)
        if not empty_check.allowed:
            return RagResponse(answer=empty_check.message or "", retrieved=[], top_score=None)

        intent = guardrail_check(query)
        print("Guardrail Status:", intent)
        if intent == "sensitive":
            return RagResponse(answer=SENSITIVE_BLOCKED_MESSAGE, retrieved=[], top_score=None)
        if intent == "jailbreak":
            return RagResponse(answer=JAILBREAK_BLOCKED_MESSAGE, retrieved=[], top_score=None)

        top_k = min(top_k, 5)
        detected_category = category_filter or self.retriever.detect_category(query)
        retrieved_items = self.retriever.retrieve(query, top_k=top_k, forced_category=detected_category, extra_items=session_documents)
        retrieved_items = _dedupe_items(retrieved_items)
        top_score = retrieved_items[0].score if retrieved_items else None
        debug_items = [
            {
                "category": item.category,
                "short_name": item.short_name,
                "score": round(item.score, 4),
                "question": item.question,
                "answer": item.answer,
            }
            for item in retrieved_items
        ]
        print("User Query:", query)
        print("Top score:", top_score)
        print("Selected category:", detected_category)

        if detected_category is not None and retrieved_items:
            topic_items = [item for item in retrieved_items if item.category == detected_category]
            if not topic_items:
                topic_items = [retrieved_items[0]]
            retrieved_items = topic_items
            top_score = retrieved_items[0].score if retrieved_items else None
            debug_items = [
                {
                    "category": item.category,
                    "short_name": item.short_name,
                    "score": round(item.score, 4),
                    "question": item.question,
                    "answer": item.answer,
                }
                for item in retrieved_items
            ]
        elif retrieved_items:
            topic_category = retrieved_items[0].category
            topic_items = [item for item in retrieved_items if item.category == topic_category]
            if topic_items:
                retrieved_items = topic_items
                top_score = retrieved_items[0].score
                debug_items = [
                    {
                        "category": item.category,
                        "short_name": item.short_name,
                        "score": round(item.score, 4),
                        "question": item.question,
                        "answer": item.answer,
                    }
                    for item in retrieved_items
                ]

        query_lower = query.lower().strip()
        explicit_category_mention = bool(detected_category and detected_category.lower() in query_lower)
        explicit_short_mention = any(
            item.short_name
            and item.short_name != "N/A"
            and re.search(rf"\b{re.escape(str(item.short_name).lower())}\b", query_lower)
            for item in retrieved_items
        )

        question_embeddings = self.retriever.embedding_service.encode([item.question for item in retrieved_items]) if retrieved_items else None
        query_embedding = self.retriever.embedding_service.encode([query]) if retrieved_items else None
        question_scores: list[float] = []
        if retrieved_items and question_embeddings is not None and query_embedding is not None:
            question_scores = [float(score) for score in (question_embeddings @ query_embedding[0]).tolist()]

        print("Retrieved Questions:", [item.question for item in retrieved_items])
        print("Similarity Scores:", question_scores)

        direct_match_threshold = 0.6
        if retrieved_items and question_scores:
            best_question_score = max(question_scores)
            best_question_index = question_scores.index(best_question_score)
            best_item = retrieved_items[best_question_index]
            if best_question_score >= direct_match_threshold and (top_score is None or top_score >= 0.35):
                answer = normalize_currency(clean_numbers(best_item.answer))
                answer = _extract_relevant_answer(answer, query)
                answer = output_filter(answer)
                if answer == "I’m sorry, I cannot share sensitive information.":
                    return RagResponse(answer=answer, retrieved=[], top_score=top_score)
                print("Retrieved Answer:", best_item.answer)
                print("Cleaned Answer:", answer)
                return RagResponse(
                    answer=format_response(answer),
                    retrieved=debug_items,
                    top_score=top_score,
                )

        if top_score is None or top_score < 0.6:
            fallback = format_response("I’m sorry, I don’t have that information at the moment.")
            return RagResponse(answer=fallback, retrieved=[], top_score=top_score)

        similarity_check = check_similarity_threshold(top_score, similarity_threshold)
        if not similarity_check.allowed:
            return RagResponse(answer=format_response(similarity_check.message or "I’m sorry, I don’t have that information at the moment."), retrieved=[], top_score=top_score)

        if explicit_category_mention or explicit_short_mention:
            context_items = retrieved_items
        else:
            context_items = retrieved_items[: min(len(retrieved_items), 5)]

        context = format_context(context_items)
        print("Final Context Passed:")
        print(context)
        answer = self.generator.generate(user_query=query, retrieved_chunks=context)
        if not answer or answer in {"I don't know based on available information.", "I’m sorry, I don’t have that information at the moment."}:
            answer = _extract_relevant_answer(retrieved_items[0].answer, query)
        answer = normalize_currency(clean_numbers(answer))
        answer = _extract_relevant_answer(answer, query)
        answer = output_filter(answer)
        if answer == "I’m sorry, I cannot share sensitive information.":
            return RagResponse(answer=answer, retrieved=[], top_score=top_score)
        print("Retrieved Answer:", answer)
        print("Cleaned Answer:", clean_numbers(answer))
        return RagResponse(answer=format_response(answer), retrieved=debug_items, top_score=top_score)



_service: BankingRAGService | None = None


def get_rag_service() -> BankingRAGService:
    global _service
    if _service is None:
        _service = BankingRAGService()
    return _service
