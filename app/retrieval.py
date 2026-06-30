"""Retrieval system: FAISS semantic search with keyword boosting."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import numpy as np

from app.catalog import Assessment
from app.config import CATALOG_PATH, TOP_K_RETRIEVAL, fastembed_model_name

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

EMBEDDINGS_FILENAME = "catalog_embeddings.npz"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-8, None)


class RetrievalEngine:
    def __init__(self, assessments: list[Assessment]):
        self.assessments = assessments
        self._name_lower_map = {a.name.lower(): i for i, a in enumerate(assessments)}
        self._keyword_index: dict[str, set[int]] = {}

        model_name = fastembed_model_name()
        embed_path = Path(CATALOG_PATH).parent / EMBEDDINGS_FILENAME

        if embed_path.exists():
            logger.info("Loading precomputed embeddings from %s", embed_path)
            data = np.load(embed_path, allow_pickle=True)
            stored_ids = {str(eid): i for i, eid in enumerate(data["entity_ids"])}
            rows = []
            for assessment in assessments:
                idx = stored_ids.get(assessment.entity_id)
                if idx is None:
                    raise ValueError(
                        f"Missing precomputed embedding for {assessment.entity_id}"
                    )
                rows.append(data["embeddings"][idx])
            self.embeddings = np.array(rows, dtype=np.float32)
            runtime_model = str(data["model"]) if "model" in data else model_name
        else:
            raise FileNotFoundError(
                f"Missing {embed_path}. Run: python scripts/precompute_embeddings.py"
            )

        self._model_name = runtime_model
        self._model: TextEmbedding | None = None

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)
        self._build_keyword_index()
        logger.info(
            "Retrieval index ready with %d assessments (query model loads on first search)",
            len(assessments),
        )

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            from fastembed import TextEmbedding

            logger.info("Loading query embedding model: %s", self._model_name)
            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    def _build_keyword_index(self) -> None:
        for i, assessment in enumerate(self.assessments):
            text = f"{assessment.name} {assessment.description}".lower()
            for key in assessment.keys:
                text += f" {key.lower()}"
            for level in assessment.job_levels:
                text += f" {level.lower()}"
            for word in set(re.findall(r"[a-z0-9#+.]+", text)):
                self._keyword_index.setdefault(word, set()).add(i)

    def _embed_query(self, query: str) -> np.ndarray:
        vector = np.array(list(self._get_model().embed([query])), dtype=np.float32)
        return _normalize(vector)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        type_boost: list[str] | None = None,
    ) -> list[tuple[Assessment, float]]:
        k = top_k or TOP_K_RETRIEVAL
        query_vec = self._embed_query(query)
        n_search = min(len(self.assessments), k * 3)
        scores, indices = self.index.search(query_vec, n_search)

        results: dict[int, float] = {}
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results[idx] = float(score)

        query_words = set(re.findall(r"[a-z0-9#+.]+", query.lower()))
        for word in query_words:
            for idx in self._keyword_index.get(word, set()):
                if idx in results:
                    results[idx] += 0.15
                else:
                    results[idx] = 0.3

        if type_boost:
            for idx, score in list(results.items()):
                if self.assessments[idx].test_type in type_boost:
                    results[idx] = score * 1.2

        ranked = sorted(results.items(), key=lambda x: x[1], reverse=True)
        return [(self.assessments[idx], score) for idx, score in ranked[:k]]

    def search_by_names(self, names: list[str]) -> list[Assessment]:
        results: list[Assessment] = []
        seen: set[str] = set()
        for name in names:
            name_lower = name.lower().strip()
            if name_lower in self._name_lower_map:
                assessment = self.assessments[self._name_lower_map[name_lower]]
                if assessment.url not in seen:
                    results.append(assessment)
                    seen.add(assessment.url)
                continue
            for a_name, idx in self._name_lower_map.items():
                if name_lower in a_name or a_name in name_lower:
                    assessment = self.assessments[idx]
                    if assessment.url not in seen:
                        results.append(assessment)
                        seen.add(assessment.url)
                    break
        return results
