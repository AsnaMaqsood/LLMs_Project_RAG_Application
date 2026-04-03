from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np
import pandas as pd

from retrieval.embedder import BankingEmbedder, get_embedder
from utils.preprocessing import build_retrieval_query, is_empty_input, normalize_text


@dataclass
class RetrievalResult:
    question: str
    answer: str
    score: float


class BankingFaissIndex:
    def __init__(
        self,
        dataset_path: str | Path,
        index_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        embeddings_path: str | Path | None = None,
        embedder: BankingEmbedder | None = None,
        top_k: int = 5,
        min_score: float = 0.35,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.index_path = Path(index_path) if index_path else self.dataset_path.with_name("faiss.index")
        self.metadata_path = Path(metadata_path) if metadata_path else self.dataset_path.with_name("faiss_metadata.json")
        self.embeddings_path = Path(embeddings_path) if embeddings_path else self.dataset_path.with_name("question_embeddings.npy")
        self.embedder = embedder or get_embedder()
        self.top_k = top_k
        self.min_score = min_score
        self._records: list[dict] = []
        self._index: faiss.Index | None = None

    def _dataset_signature(self) -> str:
        return hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()

    def _load_dataset(self) -> list[dict]:
        frame = pd.read_json(self.dataset_path, orient="records")

        if {"question", "answer"}.issubset(frame.columns):
            clean = frame[["question", "answer"]].dropna().drop_duplicates()
            return clean.to_dict(orient="records")

        if "messages" in frame.columns:
            rows: list[dict] = []
            for message_list in frame["messages"].tolist():
                if not isinstance(message_list, list):
                    continue
                user_text = None
                assistant_text = None
                for item in message_list:
                    if not isinstance(item, dict):
                        continue
                    role = str(item.get("role", "")).lower()
                    content = str(item.get("content", "")).strip()
                    if not content:
                        continue
                    if role == "user" and user_text is None:
                        user_text = content
                    elif role == "assistant" and assistant_text is None:
                        assistant_text = content
                if user_text and assistant_text:
                    rows.append({"question": user_text, "answer": assistant_text})

            clean = pd.DataFrame(rows).dropna().drop_duplicates()
            return clean.to_dict(orient="records")

        raise ValueError(
            "Unsupported dataset format. Expected either ['question','answer'] or a ['messages'] chat format."
        )

    def _save_metadata(self, signature: str, record_count: int) -> None:
        payload = {
            "dataset_signature": signature,
            "embedding_model": self.embedder.model_name,
            "dimension": self.embedder.embedding_dimension,
            "top_k": self.top_k,
            "min_score": self.min_score,
            "record_count": record_count,
            "records": self._records,
        }
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_metadata(self) -> dict:
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def build(self, force_rebuild: bool = False) -> None:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        signature = self._dataset_signature()
        if (
            not force_rebuild
            and self.index_path.exists()
            and self.metadata_path.exists()
            and self.embeddings_path.exists()
        ):
            metadata = self._load_metadata()
            if metadata.get("dataset_signature") == signature:
                self._records = metadata.get("records", [])
                self._index = faiss.read_index(str(self.index_path))
                return

        self._records = self._load_dataset()
        if not self._records:
            raise ValueError("The dataset does not contain any Q&A rows.")

        normalized_questions = [normalize_text(row["question"]) for row in self._records]
        embeddings = self.embedder.encode_texts(normalized_questions)
        if embeddings.size == 0:
            raise ValueError("Could not create embeddings from the dataset.")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        np.save(self.embeddings_path, embeddings)
        self._index = index
        self._save_metadata(signature, len(self._records))

    def load(self) -> None:
        if self._index is not None and self._records:
            return
        if not self.index_path.exists() or not self.metadata_path.exists():
            self.build(force_rebuild=True)
            return

        metadata = self._load_metadata()
        self._records = metadata.get("records", [])
        self._index = faiss.read_index(str(self.index_path))

    def search(self, query: str, history: Sequence[dict] | None = None, top_k: int | None = None) -> list[RetrievalResult]:
        if is_empty_input(query):
            return []

        self.load()
        assert self._index is not None

        search_query = build_retrieval_query(query, history=history)
        query_vector = self.embedder.encode_texts([normalize_text(search_query)])
        if query_vector.size == 0:
            return []

        limit = min(top_k or self.top_k, len(self._records))
        scores, indices = self._index.search(query_vector, limit)

        results: list[RetrievalResult] = []
        for index_id, score in zip(indices[0], scores[0]):
            if index_id < 0:
                continue
            row = self._records[index_id]
            results.append(
                RetrievalResult(
                    question=row["question"],
                    answer=row["answer"],
                    score=float(score),
                )
            )
        return results

    def build_context(self, results: Sequence[RetrievalResult]) -> str:
        parts = []
        for item in results:
            parts.append(f"Question: {item.question}\nAnswer: {item.answer}")
        return "\n\n".join(parts)

    def is_confident(self, results: Sequence[RetrievalResult]) -> bool:
        return bool(results) and results[0].score >= self.min_score


_retriever: BankingFaissIndex | None = None


def get_retriever() -> BankingFaissIndex:
    global _retriever
    if _retriever is None:
        base_dir = Path(__file__).resolve().parents[1]
        dataset_path = base_dir / "data" / "all_sheets.json"
        index_path = base_dir / "data" / "faiss.index"
        metadata_path = base_dir / "data" / "faiss_metadata.json"
        embeddings_path = base_dir / "data" / "question_embeddings.npy"
        _retriever = BankingFaissIndex(
            dataset_path=dataset_path,
            index_path=index_path,
            metadata_path=metadata_path,
            embeddings_path=embeddings_path,
        )
        _retriever.build()
    return _retriever
