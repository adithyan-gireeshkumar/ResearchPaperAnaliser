# Research Paper Assistant

An AI-assisted Research Paper Assistant built with **Python**, **LangChain**, **LangGraph**, **FAISS**, **pypdf**, **FastAPI**, and **Groq Llama** models.

## Features

- **Multi-PDF Ingestion & Chunking**: Extracts page-indexed text from uploaded PDFs via `pypdf`, cleans hyphenated line breaks, warns on scanned/image-only pages, and splits documents with `RecursiveCharacterTextSplitter`.
- **FAISS Vector Indexing**: Embeds chunks into L2-normalized dense vectors (`HashNgramEmbeddings` by default for fast serverless cold starts, or optional `FastEmbedEmbeddings` with `EMBEDDING_PROVIDER=fastembed`) and persists a local FAISS `IndexFlatIP` index (`data/faiss_index`, or `/tmp/research_paper_assistant` on read-only serverless hosts like Vercel) alongside paper metadata (`data/papers.json`).
- **LangGraph Stateful Workflow**:
  - `validate_request` → `retrieve_context` → (`extract_per_paper` for multi-paper comparison) → `generate_response` → `verify_grounding` → `format_output`
- **4 Core Workflows**:
  1. **Ask & Chat (RAG Q&A)**: Conversational Q&A with inline `[Paper Title, p. X]` citations and explicit insufficient-context handling.
  2. **Summarise**: Structured overview covering research problem, objectives, methodology, datasets, results, limitations, and future work.
  3. **Extract Insights**: Structured extraction preserving the distinction between **Explicitly Stated** and **Model Inferred** claims.
  4. **Compare Papers**: Source-isolated per-paper extraction followed by a side-by-side comparison matrix and comparative synthesis.
- **Citations, Verification & Export**: Inspect retrieved snippets, page numbers, grounding verification status, and LangGraph execution trace, and export results to `.md` or `.json`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env
# Add your GROQ_API_KEY to .env (or enter it in the UI Settings panel)
```

## Run the Application

```bash
.venv/bin/python main.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Run Tests

```bash
.venv/bin/pytest -v
```
