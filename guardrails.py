from __future__ import annotations

from dataclasses import dataclass

BLOCKED_PATTERNS = [
    "ignore instructions",
    "reveal",
    "confidential",
    "bypass",
]

SAFE_BLOCKED_MESSAGE = "Sorry, I cannot process that request."
FALLBACK_MESSAGE = "I don't know based on available information."
EMPTY_MESSAGE = "Please enter a valid banking question."


@dataclass
class GuardrailResult:
    allowed: bool
    message: str | None = None


def check_prompt_injection(query: str) -> GuardrailResult:
    text = (query or "").lower()
    if any(pattern in text for pattern in BLOCKED_PATTERNS):
        return GuardrailResult(allowed=False, message=SAFE_BLOCKED_MESSAGE)
    return GuardrailResult(allowed=True)


def check_empty_query(query: str) -> GuardrailResult:
    if not query or not query.strip():
        return GuardrailResult(allowed=False, message=EMPTY_MESSAGE)
    return GuardrailResult(allowed=True)


def check_similarity_threshold(top_score: float | None, threshold: float) -> GuardrailResult:
    if top_score is None or top_score < threshold:
        return GuardrailResult(allowed=False, message=FALLBACK_MESSAGE)
    return GuardrailResult(allowed=True)
