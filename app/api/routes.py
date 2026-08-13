"""HTTP API for MedAssist AI."""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from ..config import Settings, get_settings
from ..rag.embeddings import SentenceTransformerEmbedder
from ..rag.generator import GeminiGenerator
from ..rag.pipeline import RAGPipeline
from ..rag.vector_store import load_store_if_exists
from ..schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceAttribution,
    UploadResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)

_pipeline: RAGPipeline | None = None


def get_pipeline(settings: Settings = Depends(get_settings)) -> RAGPipeline:
    """Lazily build the singleton pipeline (embedder + generator + FAISS store).

    Tests override this dependency with lightweight fakes.
    """
    global _pipeline
    if _pipeline is None:
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        generator = GeminiGenerator(settings.gemini_api_key, settings.gemini_model)
        _pipeline = RAGPipeline(settings, embedder, generator)
    return _pipeline


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    store = load_store_if_exists(settings.index_dir)
    return HealthResponse(
        status="ok",
        index_ready=store is not None and len(store) > 0,
        total_chunks=len(store) if store else 0,
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> UploadResponse:
    """Ingest a medical PDF: parse → chunk → embed → index (persisted)."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    start = time.perf_counter()
    try:
        result = pipeline.ingest_pdf(file.filename, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info("upload completed", extra={"latency_ms": latency_ms, "extra": result})
    return UploadResponse(
        document=result["document"],
        pages=result["pages"],
        chunks=result["chunks"],
        latency_ms=latency_ms,
    )


@router.post("/query", response_model=QueryResponse)
def query_document(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Answer a question grounded in the uploaded document, with sources."""
    start = time.perf_counter()
    try:
        result = pipeline.answer(request.question, top_k=request.top_k)
    except RuntimeError as exc:
        # e.g. missing GEMINI_API_KEY — service is up but not configured
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info("query completed", extra={"latency_ms": latency_ms})
    return QueryResponse(
        answer=result["answer"],
        sources=[SourceAttribution(**source) for source in result["sources"]],
        latency_ms=latency_ms,
        stage_latencies_ms=result["stage_latencies_ms"],
    )
