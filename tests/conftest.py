import pytest

from app.config import Settings
from app.rag.pipeline import RAGPipeline

from .fakes import FakeEmbedder, FakeGenerator


@pytest.fixture
def settings(tmp_path):
    return Settings(
        gemini_api_key="test-key",
        index_dir=str(tmp_path / "index"),
        chunk_size=120,
        chunk_overlap=20,
        top_k=2,
    )


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_generator():
    return FakeGenerator()


@pytest.fixture
def pipeline(settings, fake_embedder, fake_generator):
    return RAGPipeline(settings, fake_embedder, fake_generator)
