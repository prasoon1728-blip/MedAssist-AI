"""Semantic retrieval over the FAISS store."""
from __future__ import annotations


class Retriever:
    def __init__(self, embedder, store, top_k: int = 4):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict]:
        """Embed the question and return the most similar chunks."""
        if len(self.store) == 0:
            return []
        query_vector = self.embedder.embed([question])[0]
        return self.store.search(query_vector, top_k or self.top_k)
