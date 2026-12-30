# BCA Atlas RAG Hub

A Retrieval-Augmented Generation (RAG) study assistant API built with **FastAPI**, **MongoDB Atlas Vector Search**, and **Google Gemini API**. Built to practice and showcase the skills from the **Building RAG Apps Using MongoDB** certificate (Dec 2026).

## Architecture

```text
Study Notes (.txt / .md / .pdf)
        │
        ▼
backend/ingest.py  ──► Word-aware Chunking ──► gemini-embedding-001 (3072-dim)
                                                       │
                                                       ▼
                                           MongoDB Atlas (Free M0)
                                           • vector_index (cosine)
                                           • Metadata filters: subject, source
                                                       │
                                                       ▼
backend/main.py (FastAPI POST /ask) ──► backend/retrieval.py ──► backend/ask.py (gemini-3.5-flash-lite)
                                                                       │
                                                                       ▼
                                                            Cited Answer + Source Chunks
                                                            ```

## Features (Phase 1)
- **Document Ingestion:** Parses `.txt`, `.md`, and `.pdf` files, chunks them with overlap, generates `gemini-embedding-001` embeddings (`RETRIEVAL_DOCUMENT`), and stores them in MongoDB Atlas.
- **Filtered Vector Search:** Uses `$vectorSearch` with cosine similarity and optional `subject` / `source` filtering (`RETRIEVAL_QUERY`).
- **Grounded Answers with Guardrails:** Answers strictly from retrieved context with inline citations, and replies `"Not found in your uploaded notes."` when the context does not contain the answer.
- **REST API:** FastAPI backend with interactive Swagger UI at `/docs`.

## Setup & Run Locally

1. **Clone and create a virtual environment:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/bca-atlas-rag-hub.git](https://github.com/YOUR_USERNAME/bca-atlas-rag-hub.git)
   cd bca-atlas-rag-hub
   python -m venv venv
   venv\Scripts\activate      # Windows
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your `MONGODB_URI` and `GEMINI_API_KEY`.

3. **Ingest sample notes into MongoDB Atlas:**
   ```bash
   python backend/ingest.py
   ```

4. **Create Atlas Vector Search Index:**
   Create an index named `vector_index` on `bca_rag_hub.study_chunks` with `embedding` (`3072` dimensions, `cosine`), plus `filter` fields for `subject` and `source`.

5. **Start the API:**
   ```bash
   uvicorn backend.main:app --reload
   ```
   Open `http://127.0.0.1:8000/docs` to test `POST /ask`.

## Roadmap
- [ ] Phase 2: Hybrid Search (Vector + Keyword) & Multi-Agent Router (Tutor / Quizzer / Verifier)
- [ ] Phase 3: Streamlit or React Frontend with source viewer
- [ ] Phase 4: Automated evaluation script (`eval/run_eval.py`)