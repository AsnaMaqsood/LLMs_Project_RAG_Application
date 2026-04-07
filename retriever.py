from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import faiss
import numpy as np

from embeddings import clean_numbers, format_searchable_text, get_embedding_service, normalize_currency
from index import FaissIndexManager, resolve_default_dataset_path


@dataclass
class RetrievedItem:
    category: str
    short_name: str
    question: str
    answer: str
    score: float


class SmartRetriever:
    def __init__(self, top_k: int = 5) -> None:
        base_dir = Path(__file__).resolve().parent
        dataset_path = resolve_default_dataset_path(base_dir)
        self.index_manager = FaissIndexManager(
            dataset_path=dataset_path,
            index_path=base_dir / "data" / "faiss_index.bin",
            metadata_path=base_dir / "data" / "metadata.pkl",
        )
        self.embedding_service = get_embedding_service()
        self.top_k = top_k
        self.index_manager.build_or_load()
        self.category_synonyms = {
            "current account": "Current Deposit Account",
            "saving account": "Profit and Loss Sharing Account",
            "pls account": "Profit and Loss Sharing Account",
            "lca": "Little Champs Account",
            "freelancer account": "NUST Freelancer Digital Account",
            "freelancer digital account": "NUST Freelancer Digital Account",
        }
        self.category_lookup, self.short_name_lookup = self._build_category_lookup()
        self.category_map = self._build_category_map()
        self.category_to_indices = self._build_category_index_map()

    def _build_category_lookup(self) -> tuple[dict[str, str], dict[str, str]]:
        lookup: dict[str, str] = {}
        short_lookup: dict[str, str] = {}
        for row in self.index_manager.metadata:
            cat = str(row.get("category", "Unknown")).strip()
            short = str(row.get("short_name", "")).strip()
            if cat:
                lookup[cat.lower()] = cat
            if short:
                short_lookup[short.lower()] = cat
                lookup[short.lower()] = cat
        return lookup, short_lookup

    def _build_category_index_map(self) -> dict[str, list[int]]:
        category_map: dict[str, list[int]] = {}
        for idx, row in enumerate(self.index_manager.metadata):
            category = str(row.get("category", "Unknown")).strip()
            category_map.setdefault(category, []).append(idx)
        return category_map

    def _build_category_map(self) -> dict[str, str]:
        category_map: dict[str, str] = {}
        for row in self.index_manager.metadata:
            category = str(row.get("category", "Unknown")).strip()
            short_name = str(row.get("short_name", "")).strip()
            if category:
                category_map[category.lower()] = category
            if short_name:
                category_map[short_name.lower()] = category
        for alias, canonical in self.category_synonyms.items():
            category_map[alias.lower()] = canonical
        return category_map

    def normalize_query(self, query: str) -> str:
        normalized = query.lower().strip()
        normalized = clean_numbers(normalize_currency(normalized))
        typo_fixes = {
            "teh": "the",
            "accout": "account",
            "acount": "account",
            "featres": "features",
            "fetures": "features",
            "opne": "open",
        }
        for typo, fixed in typo_fixes.items():
            normalized = re.sub(rf"\b{re.escape(typo)}\b", fixed, normalized)
        for key, value in self.category_synonyms.items():
            if key in normalized:
                normalized = normalized.replace(key, value)
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.lower()

    def detect_category(self, query: str, category_map: dict[str, str] | None = None) -> str | None:
        query_lower = self.normalize_query(query)
        if not query_lower:
            return None

        lookup = category_map or self.category_map
        ordered_keys = sorted(lookup.keys(), key=len, reverse=True)
        for key in ordered_keys:
            if key and key in query_lower:
                return lookup[key]

        return None

    @staticmethod
    def _build_query_variants(query: str) -> list[str]:
        base = normalize_currency(clean_numbers(query.lower().strip()))
        variants = [base]
        variants.append(re.sub(r"^(please\s+)?(tell me about|what is|what are|give me|show me)\s+", "", base).strip())
        variants.append(re.sub(r"[^a-z0-9\s]+", " ", base).strip())
        cleaned = []
        for variant in variants:
            variant = re.sub(r"\s+", " ", variant).strip()
            if variant and variant not in cleaned:
                cleaned.append(variant)
        return cleaned or [base]

    def _search_subset(self, query_vector: np.ndarray, indices: list[int], top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if not indices:
            empty_scores = np.empty((1, 0), dtype="float32")
            empty_indices = np.empty((1, 0), dtype="int64")
            return empty_scores, empty_indices

        assert self.index_manager.index is not None
        subset_vectors = np.vstack([self.index_manager.index.reconstruct(i) for i in indices]).astype("float32")
        subset_index = faiss.IndexFlatIP(subset_vectors.shape[1])
        subset_index.add(subset_vectors)
        scores, local_indices = subset_index.search(query_vector, min(top_k, len(indices)))

        remapped = np.full_like(local_indices, -1)
        for row_idx in range(local_indices.shape[0]):
            for col_idx, local_id in enumerate(local_indices[row_idx]):
                if local_id >= 0:
                    remapped[row_idx, col_idx] = indices[local_id]
        return scores, remapped

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        forced_category: str | None = None,
        allow_category_fallback: bool = True,
        extra_items: list[dict] | None = None,
    ) -> list[RetrievedItem]:
        normalized_query = self.normalize_query(query)
        detected_category = forced_category if forced_category is not None else self.detect_category(normalized_query, self.category_map)
        query_variants = self._build_query_variants(normalized_query)
        if detected_category:
            query_variants.append(f"{normalized_query} {detected_category.lower()}")
        query_vectors = self.embedding_service.encode(query_variants)

        print("Original Query:", query)
        print("Normalized Query:", normalized_query)
        print("Detected category:", detected_category)

        filtered_data = self.index_manager.metadata
        if detected_category is not None:
            filtered_indices = self.category_to_indices.get(detected_category, [])
            filtered_data = [item for item in self.index_manager.metadata if item.get("category") == detected_category]
            print("Filtered dataset size:", len(filtered_data))
            merged: dict[int, float] = {}
            for vector in query_vectors:
                scores, indices = self._search_subset(vector.reshape(1, -1), filtered_indices, top_k or self.top_k)
                for idx, score in zip(indices[0], scores[0]):
                    if idx < 0:
                        continue
                    boosted = float(score) + 0.2
                    merged[idx] = max(merged.get(idx, float("-inf")), boosted)
            ranked = sorted(merged.items(), key=lambda item: item[1], reverse=True)
            if allow_category_fallback and (not ranked or ranked[0][1] < 0.7):
                print("Category search weak, falling back to full dataset search.")
                return self.retrieve(query, top_k=top_k, forced_category="", allow_category_fallback=False)
            ranked = ranked[: (top_k or self.top_k)]
            scores = np.array([[score for _, score in ranked]], dtype="float32")
            indices = np.array([[idx for idx, _ in ranked]], dtype="int64") if ranked else np.empty((1, 0), dtype="int64")
        else:
            print("Filtered dataset size:", len(filtered_data))
            merged: dict[int, float] = {}
            search_k = min((top_k or self.top_k) * 8, max(len(self.index_manager.metadata), 1))
            for vector in query_vectors:
                scores, indices = self.index_manager.search(vector.reshape(1, -1), top_k=search_k)
                for idx, score in zip(indices[0], scores[0]):
                    if idx < 0:
                        continue
                    merged[idx] = max(merged.get(idx, float("-inf")), float(score))

            transient_rows: list[dict] = []
            if extra_items:
                for item in extra_items:
                    if not isinstance(item, dict):
                        continue
                    question = str(item.get("question", "")).strip()
                    answer = str(item.get("answer", "")).strip()
                    if not question or not answer:
                        continue
                    category = str(item.get("category", "Uploaded Documents")).strip() or "Uploaded Documents"
                    short_name = str(item.get("short_name", "UPL")).strip() or "UPL"
                    if detected_category is not None and category != detected_category:
                        continue
                    transient_rows.append(
                        {
                            "category": category,
                            "short_name": short_name,
                            "type": str(item.get("type", "account")).strip() or "account",
                            "question": question,
                            "answer": answer,
                        }
                    )

                if transient_rows:
                    transient_vectors = self.embedding_service.encode([format_searchable_text(row) for row in transient_rows])
                    for row_index, row_vector in enumerate(transient_vectors):
                        for vector in query_vectors:
                            score = float(np.dot(vector, row_vector))
                            if detected_category is not None:
                                score += 0.2
                            merged[len(self.index_manager.metadata) + row_index] = max(
                                merged.get(len(self.index_manager.metadata) + row_index, float("-inf")),
                                score,
                            )

            ranked = sorted(merged.items(), key=lambda item: item[1], reverse=True)
            ranked = ranked[: (top_k or self.top_k)]
            scores = np.array([[score for _, score in ranked]], dtype="float32")
            indices = np.array([[idx for idx, _ in ranked]], dtype="int64") if ranked else np.empty((1, 0), dtype="int64")

        results: list[RetrievedItem] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            if idx < len(self.index_manager.metadata):
                row = self.index_manager.metadata[idx]
            else:
                transient_idx = idx - len(self.index_manager.metadata)
                if transient_idx >= len(transient_rows):
                    continue
                row = transient_rows[transient_idx]
            results.append(
                RetrievedItem(
                    category=row.get("category", "Unknown"),
                    short_name=row.get("short_name", "N/A"),
                    question=row.get("question", ""),
                    answer=row.get("answer", ""),
                    score=float(score),
                )
            )
            if len(results) >= (top_k or self.top_k):
                break
        print("Top Retrieved:", [(item.question, round(item.score, 4)) for item in results])
        return results

    @staticmethod
    def build_context(items: Iterable[RetrievedItem]) -> str:
        chunks = []
        for item in items:
            chunks.append(
                f"Category: {item.category} ({item.short_name})\nQuestion: {item.question}\nAnswer: {item.answer}"
            )
        return "\n\n".join(chunks)
