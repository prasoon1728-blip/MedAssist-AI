import pytest
from fastapi.testclient import TestClient

from app.api.routes import get_pipeline
from app.config import Settings
from app.main import app
from app.rag.pdf_loader import PageText
from app.rag.pipeline import RAGPipeline

from .fakes import FakeEmbedder, FakeGenerator


@pytest.fixture
def client(tmp_path):
    settings = Settings(index_dir=str(tmp_path / "index"), top_k=2)
    pipeline = RAGPipeline(settings, FakeEmbedder(), FakeGenerator())
    pipeline.ingest_pages(
        "medical.pdf", [PageText(page=1, text="blood pressure guidance " * 10)]
    )

    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "index_ready" in body
    assert "total_chunks" in body


def test_query_returns_answer_sources_and_latencies(client):
    response = client.post("/query", json={"question": "What is said about blood pressure?"})
    assert response.status_code == 200
    body = response.json()
    assert "FAKE ANSWER" in body["answer"]
    assert body["sources"]
    assert body["latency_ms"] >= 0
    assert "retrieval" in body["stage_latencies_ms"]
    assert "X-Request-ID" in response.headers


def test_query_validation_rejects_short_question(client):
    response = client.post("/query", json={"question": "hi"})
    assert response.status_code == 422


def test_upload_rejects_non_pdf(client):
    response = client.post(
        "/upload", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400
