#!/usr/bin/env python3
"""Precompute catalog embeddings at build time to keep runtime RAM under 512MB."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from fastembed import TextEmbedding

from app.catalog import load_catalog
from app.config import CATALOG_PATH, fastembed_model_name


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-8, None)


def main() -> None:
    assessments = load_catalog()
    if not assessments:
        raise SystemExit("No assessments loaded")

    model_name = fastembed_model_name()
    print(f"Encoding {len(assessments)} assessments with {model_name}...")
    model = TextEmbedding(model_name=model_name)
    texts = [a.search_text for a in assessments]
    embeddings = _normalize(
        np.array(list(model.embed(texts)), dtype=np.float32)
    )

    out_path = Path(CATALOG_PATH).parent / "catalog_embeddings.npz"
    np.savez_compressed(
        out_path,
        embeddings=embeddings,
        entity_ids=np.array([a.entity_id for a in assessments]),
        model=np.array(model_name),
    )
    print(f"Wrote {out_path} shape={embeddings.shape}")


if __name__ == "__main__":
    main()
