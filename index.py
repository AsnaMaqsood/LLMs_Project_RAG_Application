from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np

from embeddings import clean_numbers, format_searchable_text, get_embedding_service, normalize_currency


class FaissIndexManager:
    def __init__(
        self,
        dataset_path: str | Path,
        index_path: str | Path,
        metadata_path: str | Path,
        embedding_model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.embedding_service = get_embedding_service()
        self.embedding_model_name = embedding_model_name
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: list[dict] = []
        self.dataset_signature: str | None = None

    def _signature(self) -> str:
        return hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()

    def _load_dataset(self) -> list[dict]:
        data = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        rows: list[dict] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            q = normalize_currency(clean_numbers(str(item.get("question", "")))).strip()
            a = normalize_currency(clean_numbers(str(item.get("answer", "")))).strip()
            if not q or not a:
                continue
            rows.append(
                {
                    "category": normalize_currency(clean_numbers(str(item.get("category", "Unknown")))).strip(),
                    "short_name": normalize_currency(clean_numbers(str(item.get("short_name", "N/A")))).strip(),
                    "type": normalize_currency(clean_numbers(str(item.get("type", "unknown")))).strip(),
                    "question": q,
                    "answer": a,
                }
            )
        return rows

    def _save_artifacts(self) -> None:
        if self.index is None:
            raise ValueError("Index has not been created.")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        payload = {
            "dataset_signature": self.dataset_signature,
            "embedding_model": self.embedding_model_name,
            "metadata": self.metadata,
        }
        with self.metadata_path.open("wb") as f:
            pickle.dump(payload, f)

    def _load_artifacts(self) -> bool:
        if not self.index_path.exists() or not self.metadata_path.exists():
            return False
        with self.metadata_path.open("rb") as f:
            payload = pickle.load(f)
        self.dataset_signature = payload.get("dataset_signature")
        self.metadata = payload.get("metadata", [])
        self.index = faiss.read_index(str(self.index_path))
        return True

    def build_or_load(self, force_rebuild: bool = False) -> None:
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.dataset_path}")

        current_signature = self._signature()
        if not force_rebuild and self.index is not None and self.dataset_signature == current_signature:
            return
        if not force_rebuild and self._load_artifacts() and self.dataset_signature == current_signature:
            return

        rows = self._load_dataset()
        texts = [format_searchable_text(x) for x in rows]
        vectors = self.embedding_service.encode(texts)

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        self.index = index
        self.metadata = rows
        self.dataset_signature = current_signature
        self._save_artifacts()

    def add_documents(self, new_items: Iterable[dict], persist: bool = True) -> int:
        docs: list[dict] = []
        for item in new_items:
            if not isinstance(item, dict):
                continue
            q = normalize_currency(clean_numbers(str(item.get("question", "")))).strip()
            a = normalize_currency(clean_numbers(str(item.get("answer", "")))).strip()
            if not q or not a:
                continue
            docs.append(
                {
                    "category": normalize_currency(clean_numbers(str(item.get("category", "Unknown")))).strip(),
                    "short_name": normalize_currency(clean_numbers(str(item.get("short_name", "N/A")))).strip(),
                    "type": normalize_currency(clean_numbers(str(item.get("type", "unknown")))).strip(),
                    "question": q,
                    "answer": a,
                }
            )

        if not docs:
            return 0

        self.build_or_load()
        assert self.index is not None

        vectors = self.embedding_service.encode([format_searchable_text(x) for x in docs])
        self.index.add(vectors)
        self.metadata.extend(docs)

        if not persist:
            return len(docs)

        existing = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        existing.extend(docs)
        self.dataset_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

        self.dataset_signature = self._signature()
        self._save_artifacts()
        return len(docs)

    def search(self, query_vector: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        self.build_or_load()
        assert self.index is not None
        k = min(top_k, len(self.metadata)) if self.metadata else 0
        if k <= 0:
            return np.empty((1, 0), dtype="float32"), np.empty((1, 0), dtype="int64")
        return self.index.search(query_vector, k)


def resolve_default_dataset_path(base_dir: Path) -> Path:
    candidates = [
        base_dir / "data" / "merged_bank_faq.json",
        base_dir / "data" / "combined_bank_chatbot_dataset.json",
        base_dir / "data" / "all_sheets.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No dataset found in data/. Expected merged_bank_faq.json, combined_bank_chatbot_dataset.json, or all_sheets.json.")
