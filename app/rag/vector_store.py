"""FAISS vector store with on-disk persistence."""
from __future__ import annotations

import json
import logging
import os

import faiss
import numpy as np

logger = logging.getLogger(__name__)

INDEX_FILE = "index.faiss"
METADATA_FILE = "metadata.json"


class FaissVectorStore:
    """Cosine-similarity store: inner product over L2-normalized embeddings."""

    def __init__(self, dimension: int, index_dir: str):
        self.dimension = dimension
        self.index_dir = index_dir
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[dict] = []

    def __len__(self) -> int:
        return int(self.index.ntotal)

    def add(self, embeddings: list[list[float]], metadata: list[dict]) -> None:
        if len(embeddings) != len(metadata):
            raise ValueError("embeddings and metadata must have the same length")
        vectors = np.asarray(embeddings, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"expected embeddings of dim {self.dimension}")
        self.index.add(vectors)
        self.metadata.extend(metadata)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        """Return up to `top_k` hits as dicts of score + chunk metadata."""
        if len(self) == 0:
            return []
        top_k = max(1, min(top_k, len(self)))
        query = np.asarray([query_embedding], dtype="float32")
        scores, indices = self.index.search(query, top_k)
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({"score": float(score), **self.metadata[int(idx)]})
        return results

    def save(self) -> None:
        os.makedirs(self.index_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.index_dir, INDEX_FILE))
        with open(os.path.join(self.index_dir, METADATA_FILE), "w", encoding="utf-8") as fh:
            json.dump(self.metadata, fh, ensure_ascii=False)
        logger.info("index persisted", extra={"extra": {"index_dir": self.index_dir, "size": len(self)}})

    @classmethod
    def load(cls, index_dir: str) -> "FaissVectorStore":
        index = faiss.read_index(os.path.join(index_dir, INDEX_FILE))
        with open(os.path.join(index_dir, METADATA_FILE), encoding="utf-8") as fh:
            metadata = json.load(fh)
        store = cls(index.d, index_dir)
        store.index = index
        store.metadata = metadata
        return store


def load_store_if_exists(index_dir: str) -> FaissVectorStore | None:
    """Load a persisted index, or return None if there is none (or it is corrupt)."""
    index_path = os.path.join(index_dir, INDEX_FILE)
    metadata_path = os.path.join(index_dir, METADATA_FILE)
    if os.path.exists(index_path) and os.path.exists(metadata_path):
        try:
            return FaissVectorStore.load(index_dir)
        except Exception:
            logger.exception("failed to load persisted index; starting with an empty store")
    return None
