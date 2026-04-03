from __future__ import annotations

from functools import lru_cache
import re
from typing import Iterable

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def clean_numbers(text: str) -> str:
    text = str(text)
    text = re.sub(r"(?<=\d)[oO](?=\d)", "0", text)
    text = re.sub(r"(\d),0o0", r"\1,000", text)
    text = re.sub(r"(\d),o00", r"\1,000", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", ",", text)
    return text


def normalize_currency(text: str) -> str:
    text = str(text)
    text = text.replace("PK Rs.", "PKR")
    text = text.replace("Rs.", "PKR")
    text = re.sub(r"\bPKR(?=\d)", "PKR ", text)
    return text


def normalize_text(text: str) -> str:
    return clean_numbers(normalize_currency(text))


def format_searchable_text(item: dict) -> str:
    category = normalize_text(str(item.get("category", "Unknown"))).strip()
    short_name = normalize_text(str(item.get("short_name", "N/A"))).strip()
    question = normalize_text(str(item.get("question", ""))).strip()
    answer = normalize_text(str(item.get("answer", ""))).strip()
    return f"Category: {category} ({short_name}) | Question: {question} | Answer: {answer}"


class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        items = [str(t) for t in texts]
        if not items:
            return np.empty((0, self.dimension), dtype="float32")
        vectors = self.model.encode(
            items,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype("float32")


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
