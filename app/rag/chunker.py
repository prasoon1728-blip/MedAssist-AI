"""Word-aware text chunking with configurable size and overlap."""
from __future__ import annotations

from .pdf_loader import PageText


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into word-boundary chunks of at most `chunk_size` characters.

    Consecutive chunks share a tail of roughly `overlap` characters so that
    sentences split across a boundary remain retrievable.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_len + added > chunk_size:
            chunks.append(" ".join(current))
            # Rebuild the overlap tail from the end of the closed chunk.
            if overlap > 0:
                tail: list[str] = []
                tail_len = 0
                for tail_word in reversed(current):
                    tail_added = len(tail_word) + (1 if tail else 0)
                    if tail_len + tail_added > overlap:
                        break
                    tail.insert(0, tail_word)
                    tail_len += tail_added
                current, current_len = tail, tail_len
            else:
                current, current_len = [], 0
            added = len(word) + (1 if current else 0)
        current.append(word)
        current_len += added

    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(
    document: str,
    pages: list[PageText],
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[dict]:
    """Chunk every page and attach source metadata for attribution."""
    records: list[dict] = []
    for page in pages:
        for chunk_index, chunk in enumerate(chunk_text(page.text, chunk_size, overlap)):
            records.append(
                {
                    "chunk_id": f"{document}::p{page.page}::c{chunk_index}",
                    "document": document,
                    "page": page.page,
                    "chunk_index": chunk_index,
                    "text": chunk,
                }
            )
    return records
