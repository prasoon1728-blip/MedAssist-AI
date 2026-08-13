"""Grounded answer generation with Gemini 2.5 Flash."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are MedAssist AI, a careful medical document assistant.

Answer the user's question using ONLY the context passages below, which were
retrieved from an uploaded medical PDF. Each passage is tagged with its page
number. Cite the page inline, e.g. (p. 3), for every claim you make. If the
context does not contain the answer, reply exactly: "The uploaded document
does not contain enough information to answer this question."

If the answer touches on diagnosis, treatment, or medication, end with a brief
reminder that this is informational only and not medical advice.

Context passages:
{context}

Question: {question}

Answer:"""


class GeminiGenerator:
    """Thin wrapper around the Gemini API. The client is created lazily so the
    service can boot (and /health can respond) without an API key configured."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.api_key = api_key
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Set it in your .env file and restart the API."
                )
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(self, question: str, contexts: list[dict]) -> str:
        context_block = "\n\n".join(
            f"[{c['document']} — p. {c['page']}] {c['text']}" for c in contexts
        )
        prompt = PROMPT_TEMPLATE.format(context=context_block, question=question)
        response = self._get_client().models.generate_content(model=self.model, contents=prompt)
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        logger.info(
            "answer generated",
            extra={"extra": {"model": self.model, "contexts": len(contexts)}},
        )
        return text
