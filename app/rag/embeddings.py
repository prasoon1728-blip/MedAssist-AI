"""Sentence-Transformers embedding wrapper.

The heavy `sentence_transformers` import happens lazily inside __init__ so the
rest of the application (and the offline test suite) never pays for it.
"""
from __future__ import annotations


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return L2-normalized embeddings (so inner product == cosine similarity)."""
        vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return vectors.tolist()
