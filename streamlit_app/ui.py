"""MedAssist AI — Streamlit chat UI.

Run with:  streamlit run streamlit_app/ui.py
Requires the FastAPI service (API_BASE_URL, default http://localhost:8000).
"""
from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
TIMEOUT = httpx.Timeout(300.0)

st.set_page_config(page_title="MedAssist AI", page_icon="🩺", layout="centered")
st.title("🩺 MedAssist AI")
st.caption(
    "Upload a medical PDF and ask questions grounded in its content. "
    "Answers come with page-level source attribution. Not medical advice."
)

# ---------------------------------------------------------------- sidebar: ingest
with st.sidebar:
    st.header("📄 Document")
    uploaded = st.file_uploader("Upload a medical PDF", type=["pdf"])
    if uploaded is not None and st.button("Ingest document", type="primary"):
        with st.spinner("Parsing → chunking → embedding → indexing…"):
            try:
                response = httpx.post(
                    f"{API_BASE}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=TIMEOUT,
                )
            except httpx.HTTPError as exc:
                st.error(f"Could not reach the API at {API_BASE}: {exc}")
            else:
                if response.status_code == 200:
                    data = response.json()
                    st.success(
                        f"Indexed **{data['chunks']}** chunks from "
                        f"**{data['pages']}** pages in {data['latency_ms']:.0f} ms."
                    )
                else:
                    st.error(f"Ingestion failed: {response.json().get('detail', response.text)}")

    st.divider()
    st.caption(f"API: `{API_BASE}`")

# ------------------------------------------------------------------ chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"Sources ({len(message['sources'])}) · {message['latency_ms']:.0f} ms"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['document']} — p. {source['page']}** "
                        f"(relevance {source['score']:.3f})"
                    )
                    st.caption(source["excerpt"])

# ---------------------------------------------------------------------- new query
if question := st.chat_input("Ask a question about the document…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving passages and generating a grounded answer…"):
            try:
                response = httpx.post(
                    f"{API_BASE}/query", json={"question": question}, timeout=TIMEOUT
                )
            except httpx.HTTPError as exc:
                st.error(f"Could not reach the API at {API_BASE}: {exc}")
                st.stop()

        if response.status_code != 200:
            st.error(f"Query failed: {response.json().get('detail', response.text)}")
            st.stop()

        data = response.json()
        st.markdown(data["answer"])
        if data["sources"]:
            with st.expander(f"Sources ({len(data['sources'])}) · {data['latency_ms']:.0f} ms"):
                for source in data["sources"]:
                    st.markdown(
                        f"**{source['document']} — p. {source['page']}** "
                        f"(relevance {source['score']:.3f})"
                    )
                    st.caption(source["excerpt"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": data["answer"],
            "sources": data["sources"],
            "latency_ms": data["latency_ms"],
        }
    )
