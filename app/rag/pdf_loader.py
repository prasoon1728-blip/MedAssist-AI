"""PDF ingestion: extract per-page text from uploaded medical PDFs."""
from __future__ import annotations

import io
from dataclasses import dataclass


@dataclass
class PageText:
    """Normalized text of a single PDF page (1-based page number)."""

    page: int
    text: str


def _normalize(text: str) -> str:
    """Collapse all whitespace runs into single spaces."""
    return " ".join(text.split())


def load_pdf_pages(source: str | bytes | io.BytesIO) -> list[PageText]:
    """Extract normalized text from every page of a PDF.

    `source` may be a file path, raw bytes, or a file-like object.
    Pages with no extractable text (e.g. pure scans) are skipped.

    Raises:
        ValueError: if no page contains extractable text.
    """
    from pypdf import PdfReader

    if isinstance(source, bytes):
        source = io.BytesIO(source)

    reader = PdfReader(source)
    pages: list[PageText] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _normalize(page.extract_text() or "")
        if text:
            pages.append(PageText(page=page_number, text=text))

    if not pages:
        raise ValueError(
            "No extractable text found in the PDF. "
            "Scanned documents must be OCR-processed before upload."
        )
    return pages
