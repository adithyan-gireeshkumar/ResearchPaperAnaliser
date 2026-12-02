"""FastAPI backend for the Research Paper Assistant."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from app.config import AVAILABLE_GROQ_MODELS, Settings
from app.graph import TaskType, build_research_graph
from app.llm import MissingApiKeyError, build_chat_llm
from app.pdf_processor import PDFExtractionError, process_pdf_bytes
from app.vector_store import PaperVectorStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class WorkflowRequest(BaseModel):
    """Payload for executing the LangGraph Research Paper Assistant workflow."""

    task: TaskType
    query: str = ""
    paper_ids: list[str] = Field(default_factory=list)
    chat_history: list[dict[str, str]] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=1, le=15)
    groq_api_key: str | None = None
    model: str | None = None


class ExportRequest(BaseModel):
    """Payload for exporting summaries, extractions, Q&A notes, or comparisons."""

    format: Literal["markdown", "json"] = "markdown"
    title: str = "research-paper-assistant-report"
    task: str = "report"
    answer: str = ""
    structured_output: dict[str, Any] | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    verification: dict[str, Any] = Field(default_factory=dict)


def _format_export_markdown(req: ExportRequest) -> str:
    lines = [
        f"# {req.title}",
        "",
        f"**Workflow Mode:** {req.task}",
        "",
        req.answer.strip(),
        "",
    ]
    if req.verification:
        lines.extend(
            [
                "## Verification Summary",
                f"- **Status:** {req.verification.get('status', 'unknown')}",
                f"- **Note:** {req.verification.get('note', '')}",
                "",
            ]
        )
    if req.citations:
        lines.append("## Retrieved Source Citations")
        for idx, cit in enumerate(req.citations, start=1):
            lines.append(
                f"{idx}. **{cit.get('paper_title', 'Unknown')}** "
                f"(`{cit.get('filename', '')}`, p. {cit.get('page', '?')}): "
                f"{cit.get('snippet', '')}"
            )
    return "\n".join(lines).strip() + "\n"


def create_app(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    llm_factory: Callable[..., BaseChatModel] | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or Settings()
    vector_store = PaperVectorStore(resolved_settings, embeddings=embeddings)
    make_llm = llm_factory or build_chat_llm

    app = FastAPI(
        title="Research Paper Assistant",
        description="RAG, Summarisation, Extraction & Comparison powered by LangChain, LangGraph, FAISS & Groq Llama",
        version="1.0.0",
    )
    app.state.settings = resolved_settings
    app.state.vector_store = vector_store

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> Response:
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return JSONResponse({"message": "Research Paper Assistant API is running."})

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        papers = vector_store.list_papers()
        return {
            "status": "ok",
            "papers_count": len(papers),
            "total_chunks": vector_store.total_chunks(),
            "default_model": resolved_settings.groq_model,
            "available_models": list(AVAILABLE_GROQ_MODELS),
            "groq_api_key_configured": bool(resolved_settings.groq_api_key),
            "chunk_size": resolved_settings.chunk_size,
            "chunk_overlap": resolved_settings.chunk_overlap,
        }

    @app.get("/api/papers")
    def list_papers() -> dict[str, Any]:
        papers = vector_store.list_papers()
        return {
            "papers": [
                {
                    "paper_id": p.paper_id,
                    "filename": p.filename,
                    "title": p.title,
                    "page_count": p.page_count,
                    "chunk_count": p.chunk_count,
                    "uploaded_at": p.uploaded_at,
                    "warnings": p.warnings,
                }
                for p in papers
            ]
        }

    @app.post("/api/papers/upload")
    async def upload_papers(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No PDF files were uploaded.")

        uploaded: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for file in files:
            filename = file.filename or "untitled.pdf"
            if not filename.lower().endswith(".pdf"):
                errors.append({"filename": filename, "error": "Only PDF files are supported."})
                continue

            try:
                content = await file.read()
                processed = process_pdf_bytes(
                    content,
                    filename=filename,
                    chunk_size=resolved_settings.chunk_size,
                    chunk_overlap=resolved_settings.chunk_overlap,
                )
                record = vector_store.add_paper(processed)
                uploaded.append(
                    {
                        "paper_id": record.paper_id,
                        "filename": record.filename,
                        "title": record.title,
                        "page_count": record.page_count,
                        "chunk_count": record.chunk_count,
                        "uploaded_at": record.uploaded_at,
                        "warnings": record.warnings,
                    }
                )
            except PDFExtractionError as exc:
                errors.append({"filename": filename, "error": str(exc)})
            except Exception as exc:
                errors.append({"filename": filename, "error": f"Failed to index '{filename}': {exc}"})

        if not uploaded and errors:
            raise HTTPException(status_code=400, detail=errors[0]["error"])

        return {"uploaded": uploaded, "errors": errors}

    @app.delete("/api/papers/{paper_id}")
    def delete_paper(paper_id: str) -> dict[str, Any]:
        removed = vector_store.remove_paper(paper_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        return {"deleted": paper_id}

    @app.post("/api/workflow/run")
    def run_workflow(req: WorkflowRequest) -> dict[str, Any]:
        papers = vector_store.list_papers()
        if not papers:
            raise HTTPException(
                status_code=400,
                detail="No research papers are indexed yet. Upload at least one PDF first.",
            )
        if req.task == "compare":
            target_count = len(req.paper_ids) if req.paper_ids else len(papers)
            if target_count < 2:
                raise HTTPException(
                    status_code=400,
                    detail="Please select at least 2 papers to run a multi-paper comparison.",
                )
        if req.task == "qa" and not req.query.strip():
            raise HTTPException(status_code=400, detail="Please provide a question.")

        try:
            llm = make_llm(
                resolved_settings,
                api_key_override=req.groq_api_key,
                model_override=req.model,
            )
        except MissingApiKeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        graph = build_research_graph(vector_store, llm)
        try:
            result = graph.invoke(
                {
                    "task": req.task,
                    "query": req.query,
                    "paper_ids": req.paper_ids,
                    "chat_history": req.chat_history,
                    "top_k": req.top_k,
                    "trace": [],
                }
            )
        except Exception as exc:
            message = str(exc)
            status_code = 429 if "rate" in message.lower() else 502
            raise HTTPException(
                status_code=status_code,
                detail=f"Groq inference failed: {message}",
            ) from exc

        return {
            "task": req.task,
            "answer": result.get("final_answer", ""),
            "structured_output": result.get("structured_output"),
            "citations": result.get("citations", []),
            "verification": result.get("verification", {}),
            "trace": result.get("trace", []),
        }

    @app.post("/api/export")
    def export_report(req: ExportRequest) -> Response:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", req.title).strip("-") or "report"
        if req.format == "json":
            body = json.dumps(req.model_dump(), indent=2)
            return Response(
                content=body,
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{safe_name}.json"'},
            )

        markdown_body = _format_export_markdown(req)
        return Response(
            content=markdown_body,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.md"'},
        )

    return app


app = create_app()
