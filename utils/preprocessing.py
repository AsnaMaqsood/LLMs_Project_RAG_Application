import re
from typing import Iterable, Sequence

_WORD_RE = re.compile(r"[^a-z0-9\s]")
FOLLOW_UP_HINTS = {
    "it",
    "that",
    "this",
    "they",
    "them",
    "there",
    "those",
    "these",
    "and",
    "also",
    "what about",
    "how about",
}
BANKING_HINTS = {
    "bank",
    "account",
    "balance",
    "transfer",
    "loan",
    "credit",
    "debit",
    "card",
    "atm",
    "deposit",
    "withdraw",
    "payment",
    "transaction",
    "interest",
    "savings",
    "finance",
    "money",
    "fund",
    "investment",
    "mobile",
    "app",
    "banking",
    "pin",
    "password",
    "login",
    "otp",
    "statement",
    "branch",
    "fee",
    "charge",
    "limit",
    "currency",
    "biometric",
    "fingerprint",
    "wallet",
    "beneficiary",
    "overdraft",
    "online",
    "internet",
}


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = _WORD_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_empty_input(text: str) -> bool:
    return not text or not text.strip()


def contains_banking_terms(text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    words = set(normalized.split())
    return bool(words.intersection(BANKING_HINTS))


def _looks_like_follow_up(query: str) -> bool:
    normalized = normalize_text(query)
    if not normalized:
        return False
    words = normalized.split()
    if len(words) <= 5:
        return True
    return any(hint in normalized for hint in FOLLOW_UP_HINTS)


def build_retrieval_query(query: str, history: Sequence[dict] | None = None, max_history_turns: int = 2) -> str:
    base_query = (query or "").strip()
    if not history:
        return base_query

    recent_user_turns = []
    for message in history:
        if message.get("role") == "user" and message.get("content"):
            recent_user_turns.append(message["content"].strip())

    if not recent_user_turns:
        return base_query

    recent_user_turns = recent_user_turns[-max_history_turns:]
    if _looks_like_follow_up(base_query):
        prefix = " ".join(recent_user_turns)
        return f"{prefix} {base_query}".strip()

    return base_query
