"""Retrieval system: FAISS semantic search with keyword boosting."""

from __future__ import annotations

import logging
import re

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.catalog import Assessment
from app.config import EMBEDDING_MODEL, TOP_K_RETRIEVAL

logger = logging.getLogger(__name__)


class RetrievalEngine:
    def __init__(self, assessments: list[Assessment]):
        self.assessments = assessments
        self._name_lower_map = {a.name.lower(): i for i, a in enumerate(assessments)}
        self._keyword_index: dict[str, set[int]] = {}

        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        search_texts = [a.search_text for a in assessments]
        logger.info("Encoding %d assessments...", len(search_texts))
        embeddings = self.model.encode(
            search_texts, show_progress_bar=False, normalize_embeddings=True
        )
        self.embeddings = np.array(embeddings, dtype=np.float32)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)
        self._build_keyword_index()
        logger.info("Retrieval engine ready with %d assessments", len(assessments))

    def _build_keyword_index(self) -> None:
        for i, assessment in enumerate(self.assessments):
            text = f"{assessment.name} {assessment.description}".lower()
            for key in assessment.keys:
                text += f" {key.lower()}"
            for level in assessment.job_levels:
                text += f" {level.lower()}"
            for word in set(re.findall(r"[a-z0-9#+.]+", text)):
                self._keyword_index.setdefault(word, set()).add(i)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        type_boost: list[str] | None = None,
    ) -> list[tuple[Assessment, float]]:
        k = top_k or TOP_K_RETRIEVAL
        query_embedding = self.model.encode(
            [query], show_progress_bar=False, normalize_embeddings=True
        )
        query_vec = np.array(query_embedding, dtype=np.float32)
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
