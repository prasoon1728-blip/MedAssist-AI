import pytest

from app.rag.chunker import chunk_pages, chunk_text
from app.rag.pdf_loader import PageText


def test_chunk_text_respects_size():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_chunk_text_overlap_shares_tail_words():
    text = " ".join(f"w{i:03d}" for i in range(80))
    chunks = chunk_text(text, chunk_size=60, overlap=15)
    assert len(chunks) >= 2
    first_tail = set(chunks[0].split()[-2:])
    second_head = set(chunks[1].split()[:2])
    assert first_tail & second_head  # overlapping words present


def test_chunk_text_rejects_bad_params():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=50, overlap=50)


def test_chunk_pages_keeps_source_metadata():
    pages = [PageText(page=1, text="alpha " * 50), PageText(page=3, text="beta " * 50)]
    chunks = chunk_pages("doc.pdf", pages, chunk_size=80, overlap=10)
    assert chunks
    for chunk in chunks:
        assert chunk["document"] == "doc.pdf"
        assert chunk["page"] in (1, 3)
        assert chunk["text"]
        assert chunk["chunk_id"].startswith("doc.pdf::p")
    assert any(chunk["page"] == 3 for chunk in chunks)
