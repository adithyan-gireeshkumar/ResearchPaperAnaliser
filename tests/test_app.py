"""End-to-end tests for PDF processing, FAISS indexing, LangGraph workflows, and FastAPI API."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.config import Settings
from app.graph import build_research_graph
from app.main import create_app
from app.pdf_processor import PDFExtractionError, clean_extracted_text, process_pdf_bytes
from app.vector_store import PaperVectorStore


class DeterministicEmbeddings(Embeddings):
    """Lightweight offline bag-of-trigrams embedding for deterministic FAISS tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        normalized = text.lower().strip()
        for idx in range(max(1, len(normalized) - 2)):
            gram = normalized[idx : idx + 3]
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:2], "big") % self.dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def make_pdf_bytes(title: str, pages: list[str], set_metadata_title: bool = True) -> bytes:
    """Create a valid multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    if set_metadata_title:
        doc.set_metadata({"title": title})
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_clean_extracted_text_rejoins_hyphens():
    raw = "Retrieval-augmented genera-\ntion improves factual   grounding.\n\n\n\nSecond paragraph."
    cleaned = clean_extracted_text(raw)
    assert "generation" in cleaned
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned


def test_process_pdf_bytes_extracts_pages_and_chunks():
    pdf_bytes = make_pdf_bytes(
        "Attention Mechanisms in RAG",
        [
            "Page one introduces retrieval-augmented generation for academic literature.",
            "Page two evaluates FAISS vector search on 10,000 scientific abstracts with F1 0.89.",
        ],
    )
    processed = process_pdf_bytes(pdf_bytes, filename="rag_paper.pdf", chunk_size=200, chunk_overlap=30)
    assert processed.title == "Attention Mechanisms in RAG"
    assert processed.page_count == 2
    assert len(processed.chunks) >= 2
    pages_seen = {c.metadata["page"] for c in processed.chunks}
    assert pages_seen == {1, 2}
    assert all(c.metadata["paper_title"] == "Attention Mechanisms in RAG" for c in processed.chunks)


def test_process_pdf_bytes_rejects_empty_text_pdf():
    doc = pymupdf.open()
    doc.new_page()  # blank page, simulating scanned image-only PDF without OCR
    blank_bytes = doc.tobytes()
    doc.close()

    with pytest.raises(PDFExtractionError, match="scanned/image-only"):
        process_pdf_bytes(blank_bytes, filename="scanned.pdf")


def test_vector_store_add_search_persist_and_remove(tmp_path: Path):
    settings = Settings(groq_api_key="test-key", data_dir=tmp_path / "data")
    embeddings = DeterministicEmbeddings()
    store = PaperVectorStore(settings, embeddings=embeddings)

    p1 = process_pdf_bytes(
        make_pdf_bytes("Paper One", ["FAISS dense vector indexing accelerates retrieval."]),
        filename="p1.pdf",
        paper_id="paper_1",
    )
    p2 = process_pdf_bytes(
        make_pdf_bytes("Paper Two", ["Graph neural networks predict molecular properties."]),
        filename="p2.pdf",
        paper_id="paper_2",
    )

    store.add_paper(p1)
    store.add_paper(p2)
    assert len(store.list_papers()) == 2

    hits = store.similarity_search("FAISS vector retrieval", paper_ids=["paper_1"], k=3)
    assert hits and all(h.paper_id == "paper_1" for h in hits)

    balanced = store.retrieve_balanced_per_paper("methods", paper_ids=["paper_1", "paper_2"], k_per_paper=1)
    assert {c.paper_id for c in balanced} == {"paper_1", "paper_2"}

    # Reload from disk to verify FAISS + manifest persistence.
    reloaded = PaperVectorStore(settings, embeddings=embeddings)
    assert len(reloaded.list_papers()) == 2
    assert reloaded.remove_paper("paper_1") is True
    assert [p.paper_id for p in reloaded.list_papers()] == ["paper_2"]


def test_vercel_defaults_and_hash_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("DATA_DIR", raising=False)
    vercel_settings = Settings()
    assert str(vercel_settings.data_dir).endswith("research_paper_assistant")

    from main import app as root_app

    assert root_app is not None

    local_settings = Settings(groq_api_key="test-key", data_dir=tmp_path / "hash_data")
    store = PaperVectorStore(local_settings)
    p = process_pdf_bytes(
        make_pdf_bytes("Hash Embedding Paper", ["FAISS cosine similarity with dense hashed vectors."]),
        filename="hash.pdf",
        paper_id="hash_1",
    )
    store.add_paper(p)
    hits = store.similarity_search("FAISS dense hashed vectors", k=2)
    assert hits and hits[0].paper_id == "hash_1"


def test_langgraph_workflows_qa_extract_and_compare(tmp_path: Path):
    settings = Settings(groq_api_key="test-key", data_dir=tmp_path / "data")
    store = PaperVectorStore(settings, embeddings=DeterministicEmbeddings())

    store.add_paper(
        process_pdf_bytes(
            make_pdf_bytes(
                "Paper Alpha",
                [
                    "Objectives: Improve biomedical QA accuracy. Method: Hybrid BM25 + FAISS retrieval.",
                    "Dataset: PubMedQA. Results: Achieved 84.2% accuracy. Limitation: English only.",
                ],
            ),
            filename="alpha.pdf",
            paper_id="alpha",
        )
    )
    store.add_paper(
        process_pdf_bytes(
            make_pdf_bytes(
                "Paper Beta",
                [
                    "Objectives: Compare dense retrievers. Method: ColBERT late interaction.",
                    "Dataset: BioASQ. Results: Reached 0.87 MRR. Limitation: High memory footprint.",
                ],
            ),
            filename="beta.pdf",
            paper_id="beta",
        )
    )

    # 1. Q&A graph run
    qa_llm = GenericFakeChatModel(
        messages=iter(
            [AIMessage(content="Paper Alpha achieved 84.2% accuracy on PubMedQA [Paper Alpha, p. 2].")]
        )
    )
    qa_res = build_research_graph(store, qa_llm).invoke(
        {"task": "qa", "query": "What accuracy did Paper Alpha achieve?", "paper_ids": ["alpha"], "top_k": 4}
    )
    assert "84.2%" in qa_res["final_answer"]
    assert qa_res["verification"]["status"] == "verified"
    assert [step["node"] for step in qa_res["trace"]] == [
        "validate_request",
        "retrieve_context",
        "generate_response",
        "verify_grounding",
        "format_output",
    ]

    # 2. Extraction graph run (explicit vs inferred)
    extract_payload = {
        "explicitly_stated": {
            "research_problem": "Biomedical QA accuracy [p. 1]",
            "objectives": "Improve biomedical QA accuracy [p. 1]",
            "methodology": "Hybrid BM25 + FAISS retrieval [p. 1]",
            "dataset": "PubMedQA [p. 2]",
            "results": "84.2% accuracy [p. 2]",
            "limitations": "English only [p. 2]",
            "future_work": "Not explicitly stated in retrieved excerpts.",
        },
        "model_inferred": {
            "research_problem": "Single-retriever systems miss lexical and semantic matches.",
            "objectives": "Balance recall and precision.",
            "methodology": "Two-stage ranking pipeline.",
            "dataset": "Domain-specific medical benchmark.",
            "results": "Competitive biomedical benchmark performance.",
            "limitations": "Multilingual transfer remains untested.",
            "future_work": "Extend hybrid retrieval to non-English corpora.",
        },
    }
    extract_llm = GenericFakeChatModel(messages=iter([AIMessage(content=json.dumps(extract_payload))]))
    extract_res = build_research_graph(store, extract_llm).invoke(
        {"task": "extract", "query": "", "paper_ids": ["alpha"], "top_k": 4}
    )
    assert extract_res["structured_output"]["type"] == "extraction"
    assert "Explicitly Stated" in extract_res["final_answer"]
    assert "Model Inferred" in extract_res["final_answer"]

    # 3. Comparison graph run (extract_per_paper for alpha + beta, then synthesis)
    alpha_profile = {
        "objectives": "Improve biomedical QA [p. 1]",
        "methods": "Hybrid BM25 + FAISS [p. 1]",
        "datasets": "PubMedQA [p. 2]",
        "evaluation_metrics": "Accuracy [p. 2]",
        "findings": "84.2% accuracy [p. 2]",
        "limitations": "English only [p. 2]",
    }
    beta_profile = {
        "objectives": "Compare dense retrievers [p. 1]",
        "methods": "ColBERT late interaction [p. 1]",
        "datasets": "BioASQ [p. 2]",
        "evaluation_metrics": "MRR [p. 2]",
        "findings": "0.87 MRR [p. 2]",
        "limitations": "High memory footprint [p. 2]",
    }
    comparison_payload = {
        "matrix": {
            "objectives": {"alpha": alpha_profile["objectives"], "beta": beta_profile["objectives"]},
            "methods": {"alpha": alpha_profile["methods"], "beta": beta_profile["methods"]},
            "datasets": {"alpha": alpha_profile["datasets"], "beta": beta_profile["datasets"]},
            "evaluation_metrics": {
                "alpha": alpha_profile["evaluation_metrics"],
                "beta": beta_profile["evaluation_metrics"],
            },
            "findings": {"alpha": alpha_profile["findings"], "beta": beta_profile["findings"]},
            "limitations": {"alpha": alpha_profile["limitations"], "beta": beta_profile["limitations"]},
        },
        "synthesis": "Paper Alpha uses hybrid retrieval on PubMedQA [p. 1], whereas Paper Beta uses ColBERT on BioASQ [p. 1].",
        "key_similarities": ["Both focus on biomedical information retrieval."],
        "key_differences": ["Different retrieval architectures and evaluation metrics."],
    }
    compare_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content=json.dumps(alpha_profile)),
                AIMessage(content=json.dumps(beta_profile)),
                AIMessage(content=json.dumps(comparison_payload)),
            ]
        )
    )
    compare_res = build_research_graph(store, compare_llm).invoke(
        {"task": "compare", "query": "", "paper_ids": ["alpha", "beta"], "top_k": 4}
    )
    assert compare_res["structured_output"]["type"] == "comparison"
    assert "extract_per_paper" in [s["node"] for s in compare_res["trace"]]
    assert "| Paper Alpha | Paper Beta |" in compare_res["final_answer"]


def test_fastapi_endpoints_upload_workflow_and_export(tmp_path: Path):
    settings = Settings(groq_api_key="", data_dir=tmp_path / "data")

    def fake_llm_factory(cfg: Settings, api_key_override: str | None = None, model_override: str | None = None):
        if not (api_key_override or cfg.groq_api_key):
            from app.llm import MissingApiKeyError

            raise MissingApiKeyError("Missing key")
        return GenericFakeChatModel(
            messages=iter([AIMessage(content="Summarised problem and method [Test Study, p. 1].")])
        )

    app = create_app(settings=settings, embeddings=DeterministicEmbeddings(), llm_factory=fake_llm_factory)
    client = TestClient(app)

    # UI & health
    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["groq_api_key_configured"] is False

    # Upload PDF
    pdf_bytes = make_pdf_bytes(
        "Test Study",
        ["We propose a LangGraph RAG assistant evaluated with FAISS and Groq Llama."],
    )
    upload_res = client.post(
        "/api/papers/upload",
        files=[("files", ("test_study.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload_res.status_code == 200
    paper_id = upload_res.json()["uploaded"][0]["paper_id"]

    # Missing API key returns 400 with clear guidance
    no_key_res = client.post(
        "/api/workflow/run",
        json={"task": "summarize", "paper_ids": [paper_id]},
    )
    assert no_key_res.status_code == 400

    # Passing key works
    run_res = client.post(
        "/api/workflow/run",
        json={"task": "summarize", "paper_ids": [paper_id], "groq_api_key": "gsk_test"},
    )
    assert run_res.status_code == 200
    payload = run_res.json()
    assert "LangGraph" in payload["answer"] or "Summarised" in payload["answer"]
    assert payload["citations"]

    # Export Markdown & JSON
    md_res = client.post(
        "/api/export",
        json={
            "format": "markdown",
            "title": "Summary Report",
            "task": "summarize",
            "answer": payload["answer"],
            "citations": payload["citations"],
            "verification": payload["verification"],
        },
    )
    assert md_res.status_code == 200
    assert "# Summary Report" in md_res.text

    # Delete paper
    del_res = client.delete(f"/api/papers/{paper_id}")
    assert del_res.status_code == 200
    assert client.get("/api/papers").json()["papers"] == []
