from app.rag.pdf_loader import PageText
from app.rag.pipeline import EMPTY_INDEX_MESSAGE, RAGPipeline

PAGES = [
    PageText(page=1, text="Hypertension is commonly managed with lifestyle changes and medication. " * 3),
    PageText(page=2, text="Type 2 diabetes requires regular monitoring of blood glucose levels. " * 3),
]


def test_ingest_pages_and_answer(pipeline, fake_generator):
    result = pipeline.ingest_pages("medical.pdf", PAGES)
    assert result["chunks"] > 0
    assert {"chunking", "embedding", "indexing"} <= set(result["stage_latencies_ms"])

    response = pipeline.answer("How is hypertension managed?")
    assert "FAKE ANSWER" in response["answer"]
    assert response["sources"]
    assert all("page" in source for source in response["sources"])
    assert {"embedding", "retrieval", "generation"} <= set(response["stage_latencies_ms"])

    # the generator received the actual question and retrieved contexts
    call = fake_generator.calls[0]
    assert call["question"] == "How is hypertension managed?"
    assert call["contexts"]


def test_answer_with_empty_index(pipeline, fake_generator):
    response = pipeline.answer("anything at all?")
    assert response["answer"] == EMPTY_INDEX_MESSAGE
    assert response["sources"] == []
    assert fake_generator.calls == []  # never calls the LLM without context


def test_index_persists_across_instances(settings, fake_embedder, fake_generator):
    first = RAGPipeline(settings, fake_embedder, fake_generator)
    first.ingest_pages(
        "medical.pdf",
        [PageText(page=1, text="Aspirin reduces the risk of cardiovascular events.")],
    )

    # a brand-new pipeline instance reloads the persisted FAISS index
    second = RAGPipeline(settings, fake_embedder, fake_generator)
    response = second.answer("What reduces cardiovascular risk?")
    assert response["sources"]
    assert response["sources"][0]["document"] == "medical.pdf"
