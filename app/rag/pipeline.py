"""End-to-end RAG orchestration with per-stage latency tracking."""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Iterator

from ..config import Settings
from .chunker import chunk_pages
from .pdf_loader import PageText, load_pdf_pages
from .vector_store import FaissVectorStore, load_store_if_exists

logger = logging.getLogger(__name__)

EMPTY_INDEX_MESSAGE = (
    "No document has been indexed yet. Upload a medical PDF first, then ask your question."
)


class RAGPipeline:
    """Coordinates ingestion (PDF → chunks → embeddings → FAISS) and
    question answering (query → retrieval → grounded generation)."""

    def __init__(
        self,
        settings: Settings,
        embedder,
        generator,
        store: FaissVectorStore | None = None,
    ):
        self.settings = settings
        self.embedder = embedder
        self.generator = generator
        self._store = store
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ utils
    @contextmanager
    def _timed(self, stage: str, timings: dict[str, float]) -> Iterator[None]:
        start = time.perf_counter()
        yield
        timings[stage] = round((time.perf_counter() - start) * 1000, 2)

    def _ensure_store(self) -> FaissVectorStore:
        if self._store is None:
            self._store = load_store_if_exists(self.settings.index_dir) or FaissVectorStore(
                self.embedder.dimension, self.settings.index_dir
            )
        return self._store

    # -------------------------------------------------------------- ingestion
    def ingest_pdf(self, document: str, pdf_bytes: bytes) -> dict:
        """Full ingestion path from raw PDF bytes."""
        timings: dict[str, float] = {}
        with self._timed("pdf_parse", timings):
            pages = load_pdf_pages(pdf_bytes)
        return self.ingest_pages(document, pages, timings=timings)

    def ingest_pages(
        self,
        document: str,
        pages: list[PageText],
        timings: dict[str, float] | None = None,
    ) -> dict:
        """Chunk, embed, and index pre-parsed pages (also used by tests)."""
        timings = timings if timings is not None else {}
        with self._timed("chunking", timings):
            chunks = chunk_pages(
                document, pages, self.settings.chunk_size, self.settings.chunk_overlap
            )
        with self._timed("embedding", timings):
            vectors = self.embedder.embed([chunk["text"] for chunk in chunks])
        with self._lock, self._timed("indexing", timings):
            store = self._ensure_store()
            store.add(vectors, chunks)
            store.save()

        logger.info(
            "document ingested",
            extra={"extra": {"document": document, "pages": len(pages), "chunks": len(chunks)}},
        )
        return {
            "document": document,
            "pages": len(pages),
            "chunks": len(chunks),
            "stage_latencies_ms": timings,
        }

    # --------------------------------------------------------------- answering
    def answer(self, question: str, top_k: int | None = None) -> dict:
        timings: dict[str, float] = {}
        store = self._ensure_store()
        if len(store) == 0:
            return {"answer": EMPTY_INDEX_MESSAGE, "sources": [], "stage_latencies_ms": timings}

        with self._timed("embedding", timings):
            query_vector = self.embedder.embed([question])[0]
        with self._timed("retrieval", timings):
            hits = store.search(query_vector, top_k or self.settings.top_k)
        with self._timed("generation", timings):
            answer_text = self.generator.generate(question, hits)

        sources = [
            {
                "document": hit["document"],
                "page": hit["page"],
                "score": round(hit["score"], 4),
                "excerpt": hit["text"][:220] + ("…" if len(hit["text"]) > 220 else ""),
            }
            for hit in hits
        ]
        return {"answer": answer_text, "sources": sources, "stage_latencies_ms": timings}
