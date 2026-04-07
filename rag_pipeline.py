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
    """STEP 7: Build context with ONLY Q&A pairs (no raw descriptions)"""
    lines = ["Context:"]
    for chunk in chunks:
        question = chunk.get("question", "") if isinstance(chunk, dict) else getattr(chunk, "question", "")
        answer = chunk.get("answer", "") if isinstance(chunk, dict) else getattr(chunk, "answer", "")
        # Only include if both Q&A exist
        if question and answer:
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


# ============================================================================
# 9-STEP FIXES: Stabilize, improve context, prevent generic answers
# ============================================================================

def _is_vague_query(query: str) -> bool:
    """STEP 8: Detect vague/generic queries that need expansion"""
    q_lower = query.strip().lower()
    if len(q_lower) < 10:
        return True
    vague_patterns = [
        r"^(what|tell me|about|information|details?)$",
        r"^(how|can|do|is|are|what) (account|card|document)?s?$",
    ]
    return any(re.match(pattern, q_lower) for pattern in vague_patterns)


def _expand_vague_query(query: str) -> str:
    """STEP 8: Expand vague queries with related keywords for better retrieval"""
    q = query.strip().lower()
    print(f"[EXPAND] Vague query: '{q}'")
    
    keywords = {
        "university": "university admissions requirements process documents eligibility",
        "admission": "university admissions requirements process documents eligibility",
        "account": "account opening requirements eligibility documents types features",
        "card": "card types features benefits requirements eligibility",
        "loan": "loan types amounts interest rates eligibility requirements process",
        "service": "service features benefits how to use requirements",
        "fee": "fee charges costs rates account facility",
    }
    
    expanded = q
    for keyword, expansion in keywords.items():
        if keyword in q:
            expanded = f"{q} {expansion}"
            print(f"[EXPAND] → '{expanded}'")
            break
    
    return expanded if expanded != q else q


def _contains_generic_phrases(response: str) -> bool:
    """STEP 5: Detect and reject generic/unhelpful responses"""
    generic_patterns = [
        r"\bit\s+depends\b",
        r"\btypically\b",
        r"\bgenerally\b",
        r"\bis\s+typically\b",
        r"\bcan\s+vary\b",
        r"\bmay\s+depend\b",
        r"\bit\s+may\s+vary\b",
        r"\binformation\s+varies\b",
    ]
    response_lower = response.lower()
    for pattern in generic_patterns:
        if re.search(pattern, response_lower):
            print(f"[GENERIC_FILTER] Detected: {pattern}")
            return True
    return False


def _is_high_confidence_direct(top1_score: float, top2_score: float = 0.0) -> bool:
    """STEP 3: Direct answer shortcut - high confidence matches bypass LLM"""
    if top1_score >= 0.85 and (top1_score - top2_score) >= 0.15:
        print(f"[DIRECT_ANSWER] Score {top1_score:.4f} >= 0.85 with margin {(top1_score - top2_score):.4f}")
        return True
    return False


def _smart_context_selection(retrieved_items, weak_cutoff: float = 0.60) -> list:
    """STEP 2: Smart context selection to avoid information dumping"""
    if not retrieved_items:
        print("[CONTEXT_SELECT] No items to select")
        return []
    
    top1 = retrieved_items[0]
    top2_score = retrieved_items[1].score if len(retrieved_items) > 1 else 0.0
    
    # CASE 1: Strong single match - use ONLY top1
    if top1.score >= 0.75 and (top1.score - top2_score) >= 0.15:
        print(f"[CONTEXT_SELECT] CASE 1: Strong single match {top1.score:.4f}")
        return [top1]
    
    # CASE 2: Multiple relevant matches
    if top1.score >= 0.65:
        threshold = top1.score - 0.1
        related = [item for item in retrieved_items if item.score >= threshold]
        selected = related[:3]  # Max 3 chunks
        print(f"[CONTEXT_SELECT] CASE 2: {len(selected)} related chunks (threshold {threshold:.4f})")
        return selected
    
    # CASE 3: Weak retrieval - fallback
    if top1.score < weak_cutoff:
        print(f"[CONTEXT_SELECT] CASE 3: Weak retrieval {top1.score:.4f} < {weak_cutoff:.2f}")
        return []
    
    print(f"[CONTEXT_SELECT] DEFAULT: Top 3 items")
    return retrieved_items[:3]


def _extract_relevant_answer(answer: str, query: str) -> str:
    cleaned_answer = clean_numbers(normalize_currency(_clean_fallback_answer(answer)))
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    query_lower = query.lower()

    if "currency" in query_lower or "currencies" in query_lower:
        codes = re.findall(r"\b(PKR|USD|GBP|EUR|JPY|AED)\b", answer.upper())
        seen: set[str] = set()
        ordered_codes: list[str] = []
        for code in codes:
            if code not in seen:
                seen.add(code)
                ordered_codes.append(code)
        if ordered_codes:
            return ", ".join(ordered_codes)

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


def _has_currency_cues(text: str) -> bool:
    lowered = text.lower()
    if "currency" in lowered or "currencies" in lowered or "fcy" in lowered or "lcy" in lowered:
        return True
    return bool(re.search(r"\b(PKR|USD|GBP|EUR|JPY|AED)\b", text.upper()))


def _select_best_item_index(query: str, retrieved_items, question_scores: list[float]) -> int:
    if not retrieved_items:
        return 0
    if not question_scores or len(question_scores) != len(retrieved_items):
        return 0

    best_index = question_scores.index(max(question_scores))
    query_lower = query.lower()
    asks_currency = "currency" in query_lower or "currencies" in query_lower
    if not asks_currency:
        return best_index

    currency_candidates: list[tuple[int, float]] = []
    for idx, item in enumerate(retrieved_items):
        combined_text = f"{item.question} {item.answer}"
        if _has_currency_cues(combined_text):
            currency_candidates.append((idx, question_scores[idx]))

    if currency_candidates:
        currency_candidates.sort(key=lambda pair: pair[1], reverse=True)
        return currency_candidates[0][0]

    return best_index


def _extract_named_products(text: str) -> set[str]:
    patterns = [
        r"\b[A-Z][A-Za-z'&-]*(?:\s+[A-Z][A-Za-z'&-]*)*\s+(?:Account|Accounts|Finance|Card|Deposit|Deposits|Policy)\b",
        r"\bNUST\s+[A-Z][A-Za-z'&-]*(?:\s+[A-Z][A-Za-z'&-]*)*\b",
    ]
    names: set[str] = set()
    for pattern in patterns:
        for match in re.findall(pattern, text):
            cleaned = re.sub(r"\s+", " ", match).strip().lower()
            if cleaned:
                names.add(cleaned)
    return names


def _mentions_unknown_product(answer: str, retrieved_items, query: str) -> bool:
    answer_names = _extract_named_products(answer)
    if not answer_names:
        return False

    context_text = query
    for item in retrieved_items:
        context_text += f"\n{item.question}\n{item.answer}\n{item.category}\n{item.short_name}"
    context_names = _extract_named_products(context_text)
    if not context_names:
        return False

    return any(name not in context_names for name in answer_names)


def _answer_currency_query(query: str, retrieved_items) -> str | None:
    query_lower = query.lower()
    if "currency" not in query_lower and "currencies" not in query_lower:
        return None

    for item in retrieved_items:
        extracted = _extract_relevant_answer(item.answer, query)
        codes = [code.strip() for code in extracted.split(",") if code.strip()]
        if codes:
            unique_codes: list[str] = []
            seen: set[str] = set()
            for code in codes:
                upper_code = code.upper()
                if upper_code not in seen:
                    seen.add(upper_code)
                    unique_codes.append(upper_code)
            if unique_codes:
                return f"Available currencies are {', '.join(unique_codes)}."
    return None


def _recent_conversation(chat_history: list[dict] | None, max_messages: int = 6) -> list[dict]:
    if not chat_history:
        return []
    cleaned: list[dict] = []
    for item in chat_history:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    return cleaned[-max_messages:]


def _build_memory_block(chat_history: list[dict] | None, max_messages: int = 6) -> str:
    recent = _recent_conversation(chat_history, max_messages=max_messages)
    if not recent:
        return ""
    lines: list[str] = []
    for item in recent:
        speaker = "User" if item["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {item['content']}")
    return "\n".join(lines)


def _build_contextual_query(query: str, chat_history: list[dict] | None) -> str:
    """STEP 4: Improve follow-up handling - combine short queries with previous context"""
    text = query.strip()
    text = re.sub(r"^(?:no\s*,?\s*i\s*mean\s*|i\s*mean\s*|actually\s*,?\s*|sorry\s*,?\s*)", "", text, flags=re.IGNORECASE).strip()
    word_count = len(text.split())
    recent = _recent_conversation(chat_history)
    
    if not recent:
        return text

    user_turns = [item["content"] for item in recent if item["role"] == "user"]
    if not user_turns:
        return text

    def _is_referential(content: str) -> bool:
        lowered = content.lower().strip()
        if not lowered:
            return False
        referential_patterns = [
            r"\bit\b", r"\bthat\b", r"\bthis\b", r"\bthey\b", r"\bthose\b",
            r"\bthese\b", r"\bits\b", r"\btheir\b", r"\bthem\b", r"\bthis\s+account\b",
            r"^what about\b", r"^and what about\b", r"^how about\b", r"^which\b",
            r"^what\b", r"^why\b", r"^how\b", r"^and\b", r"^also\b", r"^same\b",
            r"\bdifference\b", r"\bfeatures?\b", r"\bpros?\b",
        ]
        return any(re.search(pattern, lowered) for pattern in referential_patterns)

    last_user = user_turns[-1]
    anchor_user = last_user
    if _is_referential(last_user):
        for candidate in reversed(user_turns[:-1]):
            if not _is_referential(candidate):
                anchor_user = candidate
                break

    if not anchor_user:
        return text

    q_lower = text.lower()
    
    # For SHORT queries (< 5 words), combine with previous
    if word_count < 5:
        follow_up_markers = [
            r"\bit\b", r"\bthat\b", r"\bthis\b", r"\bthey\b", r"\bthose\b",
            r"\bthese\b", r"\bits\b", r"\btheir\b", r"\bthem\b",
            r"^what about\b", r"^and what about\b", r"^how about\b",
            r"^which", r"^what", r"^why", r"^how", r"^and\b",
            r"^also\b", r"^same\b", r"\bdifference\b",
        ]
        follow_up = any(re.search(pattern, q_lower) for pattern in follow_up_markers)
        if follow_up:
            combined = f"{anchor_user} {text}"
            print(f"[FOLLOW_UP] Combined: '{combined}'")
            return combined
    
    # Standard follow-up for normal-length
    follow_up_markers = [
        r"\bit\b", r"\bthat\b", r"\bthis\b", r"\bthey\b",
        r"^what about\b", r"^and what about\b", r"^which",
    ]
    follow_up = any(re.search(pattern, q_lower) for pattern in follow_up_markers)
    if follow_up:
        return f"Previous question: {anchor_user}. Follow-up: {text}"

    return text


class BankingRAGService:
    def __init__(self) -> None:
        self.retriever = SmartRetriever(top_k=8)  # STEP 1: Retrieve 8 initially
        self.generator = LLMGenerator(Path(__file__).resolve().parent / "model")

    def ask(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.65,
        category_filter: str | None = None,
        session_documents: list[dict] | None = None,
        chat_history: list[dict] | None = None,
    ) -> RagResponse:
        print("\n" + "="*70)
        print(f"[QUERY] {query}")
        
        # Security checks
        empty_check = check_empty_query(query)
        if not empty_check.allowed:
            return RagResponse(answer=empty_check.message or "", retrieved=[], top_score=None)

        intent = guardrail_check(query)
        print(f"[GUARDRAIL] {intent}")
        if intent == "sensitive":
            return RagResponse(answer=SENSITIVE_BLOCKED_MESSAGE, retrieved=[], top_score=None)
        if intent == "jailbreak":
            return RagResponse(answer=JAILBREAK_BLOCKED_MESSAGE, retrieved=[], top_score=None)

        # STEP 8: Expand vague queries
        working_query = query
        if _is_vague_query(query):
            working_query = _expand_vague_query(query)
        
        # STEP 4: Handle follow-ups
        contextual_query = _build_contextual_query(working_query, chat_history)
        memory_block = _build_memory_block(chat_history)

        # STEP 1: Retrieve top 8 initially, then select smartly
        detected_category = category_filter or self.retriever.detect_category(contextual_query)
        retrieved_items = self.retriever.retrieve(
            contextual_query,
            top_k=8,  # Always 8 for stability
            forced_category=detected_category,
            extra_items=session_documents,
        )
        
        print(f"[RETRIEVAL] Got {len(retrieved_items)} items")
        retrieved_items = _dedupe_items(retrieved_items)
        top_score = retrieved_items[0].score if retrieved_items else None
        
        if top_score:
            print(f"[TOP_SCORE] {top_score:.4f}, {len(retrieved_items)} items, Top question: '{retrieved_items[0].question[:50]}...'")
        
        # STEP 2: Smart context selection
        weak_cutoff = max(0.45, min(0.65, similarity_threshold))
        if retrieved_items:
            context_items = _smart_context_selection(retrieved_items, weak_cutoff=weak_cutoff)
        else:
            context_items = []
        
        # Weak retrieval -> fallback
        if not context_items or top_score is None or top_score < weak_cutoff:
            print("[DECISION] Weak retrieval -> fallback")
            fallback = format_response("I'm sorry, I don't have that information at the moment.")
            return RagResponse(answer=fallback, retrieved=[], top_score=top_score)
        
        # STEP 3: Direct answer shortcut for high-confidence
        if len(context_items) >= 1:
            top2_score = context_items[1].score if len(context_items) > 1 else 0.0
            if _is_high_confidence_direct(context_items[0].score, top2_score):
                best_item = context_items[0]
                answer = normalize_currency(clean_numbers(best_item.answer))
                answer = _extract_relevant_answer(answer, contextual_query)
                answer = _render_conversational_exact_answer(answer)
                answer = output_filter(answer)
                print("[DECISION] Direct shortcut (no LLM)")
                if answer != "I'm sorry, I cannot share sensitive information.":
                    debug_items = [
                        {
                            "category": item.category,
                            "short_name": item.short_name,
                            "score": round(item.score, 4),
                            "question": item.question,
                            "answer": item.answer,
                        }
                        for item in context_items
                    ]
                    return RagResponse(
                        answer=format_response(answer),
                        retrieved=debug_items,
                        top_score=top_score,
                    )
        
        # Currency handling
        currency_answer = _answer_currency_query(contextual_query, context_items)
        if currency_answer is not None:
            currency_answer = output_filter(currency_answer)
            if currency_answer != "I'm sorry, I cannot share sensitive information.":
                debug_items = [
                    {
                        "category": item.category,
                        "short_name": item.short_name,
                        "score": round(item.score, 4),
                        "question": item.question,
                        "answer": item.answer,
                    }
                    for item in context_items
                ]
                print("[DECISION] Currency query")
                return RagResponse(answer=format_response(currency_answer), retrieved=debug_items, top_score=top_score)
        
        # Similarity check
        similarity_check = check_similarity_threshold(top_score, similarity_threshold)
        if not similarity_check.allowed:
            print(f"[DECISION] Similarity check failed ({top_score:.4f} < {similarity_threshold})")
            return RagResponse(
                answer=format_response(similarity_check.message or "I'm sorry, I don't have that information at the moment."),
                retrieved=[],
                top_score=top_score
            )
        
        # STEP 7: Build context with ONLY Q&A pairs
        context = format_context(context_items)
        print(f"[CONTEXT] {len(context)} chars, {len(context_items)} chunks")
        
        # Callgenerator
        prompt_query = query
        if memory_block:
            prompt_query = f"Conversation memory:\n{memory_block}\n\nCurrent question: {query}"
        
        print("[LLM] Calling generator...")
        answer = self.generator.generate(user_query=prompt_query, retrieved_chunks=context)
        print(f"[LLM_RESP] {answer[:80]}...")
        
        # STEP 5: Reject generic responses
        if _contains_generic_phrases(answer):
            print("[DECISION] Generic response -> fallback to extraction")
            answer = _extract_relevant_answer(context_items[0].answer, contextual_query)
        
        # Clean and validate
        answer = normalize_currency(clean_numbers(answer))
        answer = _extract_relevant_answer(answer, contextual_query)
        
        if _mentions_unknown_product(answer, context_items, contextual_query):
            print("[DECISION] Unknown product detected")
            answer = _extract_relevant_answer(context_items[0].answer, contextual_query)
        
        answer = _render_conversational_exact_answer(answer)
        answer = output_filter(answer)
        
        print("[COMPLETE]")
        print("="*70 + "\n")
        
        if answer == "I'm sorry, I cannot share sensitive information.":
            return RagResponse(answer=answer, retrieved=[], top_score=top_score)
        
        debug_items = [
            {
                "category": item.category,
                "short_name": item.short_name,
                "score": round(item.score, 4),
                "question": item.question,
                "answer": item.answer,
            }
            for item in context_items
        ]
        
        return RagResponse(answer=format_response(answer), retrieved=debug_items, top_score=top_score)


_service: BankingRAGService | None = None


def get_rag_service() -> BankingRAGService:
    global _service
    if _service is None:
        _service = BankingRAGService()
    return _service
