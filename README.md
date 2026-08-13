# MedAssist AI 🩺

A production-style **Retrieval-Augmented Generation (RAG)** assistant for medical PDFs.
Upload a medical document, ask questions in natural language, and get answers generated
by **Gemini 2.5 Flash** — each one grounded in the document with **page-level source attribution**.

> ⚕️ **Disclaimer:** MedAssist AI is an engineering demo. It is **not a medical device**
> and its answers are **not medical advice**.

---

## ✨ Features

- **PDF ingestion** with per-page text extraction (pypdf)
- **Word-aware chunking** with configurable size and overlap
- **Semantic embeddings** via Sentence Transformers (`all-MiniLM-L6-v2`)
- **FAISS vector search** with a persistent, on-disk index
- **Grounded generation** with Gemini 2.5 Flash and inline page citations
- **Source attribution** — every answer ships with document, page, relevance score, and excerpt
- **FastAPI REST API** with request-ID and latency middleware
- **Streamlit UI** for upload, chat, and source inspection
- **Structured JSON logging** and per-stage latency tracking
- **Pytest suite** covering chunking, the vector store, the pipeline, and the API
- **Docker + docker-compose** for one-command deployment

## 🧠 The RAG pipeline

```
PDF ─▶ page text extraction (pypdf) ─▶ chunking (size 500, overlap 80)
    ─▶ embeddings (Sentence Transformers, L2-normalized)
    ─▶ FAISS IndexFlatIP (cosine similarity) ─▶ persisted to disk

Query ─▶ embedding ─▶ top-k retrieval ─▶ grounded prompt
    ─▶ Gemini 2.5 Flash ─▶ answer + page citations + source excerpts + stage latencies
```

## 🚀 Quickstart

### 1. Configure

```bash
cp .env.example .env
# then add your Gemini API key → https://aistudio.google.com/app/apikey
```

### 2a. Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload          # API → http://localhost:8000
streamlit run streamlit_app/ui.py      # UI  → http://localhost:8501
```

### 2b. Run with Docker

```bash
docker compose up --build
```

### 3. Use it

1. Open the Streamlit UI and upload a medical PDF in the sidebar.
2. Ask questions in the chat.
3. Expand **Sources** under any answer to inspect the exact pages used.

## 🔌 API

| Method | Endpoint  | Description                                 |
| ------ | --------- | ------------------------------------------- |
| GET    | `/health` | Service and index status                    |
| POST   | `/upload` | Ingest a PDF (multipart form, field `file`) |
| POST   | `/query`  | Ask a question: `{"question": "...", "top_k": 4}` |

```bash
curl -F "file=@cardiology.pdf" http://localhost:8000/upload

curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What are the treatment recommendations?"}'
```

Interactive docs: `http://localhost:8000/docs`

## 🧪 Testing

```bash
pytest
```

Tests use deterministic fake embedders/generators, so they run fast and fully
offline — no model downloads and no API keys required.

## ⚙️ Configuration

| Variable          | Default                                  | Description                    |
| ----------------- | ---------------------------------------- | ------------------------------ |
| `GEMINI_API_KEY`  | —                                        | Required for answer generation |
| `GEMINI_MODEL`    | `gemini-2.5-flash`                       | Generation model               |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model                |
| `INDEX_DIR`       | `data/index`                             | FAISS persistence directory    |
| `CHUNK_SIZE`      | `500`                                    | Chunk size in characters       |
| `CHUNK_OVERLAP`   | `80`                                     | Overlap between chunks         |
| `TOP_K`           | `4`                                      | Retrieved passages per query   |
| `API_BASE_URL`    | `http://localhost:8000`                  | API URL used by the UI         |

## 📁 Project structure

```
app/
├── main.py              # FastAPI app + request-latency middleware
├── config.py            # Environment-based settings
├── logging_config.py    # Structured JSON logging
├── schemas.py           # Pydantic request/response models
├── api/routes.py        # /health, /upload, /query
└── rag/
    ├── pdf_loader.py    # PDF page extraction
    ├── chunker.py       # Word-aware chunking with overlap
    ├── embeddings.py    # Sentence-Transformers wrapper
    ├── vector_store.py  # FAISS store + disk persistence
    ├── retriever.py     # Top-k semantic retrieval
    ├── generator.py     # Gemini 2.5 Flash grounded generation
    └── pipeline.py      # End-to-end orchestration + stage timings
streamlit_app/ui.py      # Chat UI with source inspection
tests/                   # Pytest suite (offline, deterministic)
Dockerfile, docker-compose.yml
```

## 📈 Observability

- Every request gets an `X-Request-ID` header and a JSON log line with total latency.
- `/query` responses include `stage_latencies_ms` for `embedding`, `retrieval`,
  and `generation`, so slow stages are easy to spot.

## 🛠️ Engineering notes

Getting a RAG demo running is easy; making it **reliable, observable, testable,
and containerized** is where the real work is:

- the FAISS index is **persisted** and survives restarts;
- the embedder and generator are **dependency-injected**, so tests run offline and fast;
- all logs are **structured JSON** with per-stage latency;
- the whole stack runs with **one `docker compose up`**.
