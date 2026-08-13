"""Deterministic fakes so the test suite runs fast and fully offline.

No model downloads, no API keys: similar text produces similar vectors, and
the generator returns a fixed, inspectable answer.
"""
from __future__ import annotations

import math


class FakeEmbedder:
    """Char-histogram embedder: texts with similar characters get similar vectors."""

    dimension = 16

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            for char in text.lower():
                vec[ord(char) % self.dimension] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append([x / norm for x in vec])
        return vectors


class FakeGenerator:
    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, question: str, contexts: list[dict]) -> str:
        self.calls.append({"question": question, "contexts": contexts})
        return f"FAKE ANSWER grounded in {len(contexts)} passage(s)"
