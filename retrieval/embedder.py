from functools import lru_cache
from typing import Iterable

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class BankingEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)

    def encode_texts(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.empty((0, self.embedding_dimension), dtype="float32")

        embeddings = self.model.encode(
            items,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype("float32")

    @property
    def embedding_dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())


@lru_cache(maxsize=1)
def get_embedder() -> BankingEmbedder:
    return BankingEmbedder()
