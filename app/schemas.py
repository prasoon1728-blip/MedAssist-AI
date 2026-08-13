"""Pydantic request/response models for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class SourceAttribution(BaseModel):
    document: str
    page: int
    score: float
    excerpt: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Natural-language question about the uploaded PDF")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Override the number of retrieved passages")


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceAttribution]
    latency_ms: float
    stage_latencies_ms: dict[str, float]


class UploadResponse(BaseModel):
    document: str
    pages: int
    chunks: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    total_chunks: int
