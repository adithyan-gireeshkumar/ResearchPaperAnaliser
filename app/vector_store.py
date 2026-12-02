"""FAISS vector store management and paper registry persistence."""

from __future__ import annotations

import json
import shutil
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.pdf_processor import ProcessedPaper


@dataclass
class PaperRecord:
    """Metadata stored for each indexed research paper."""

    paper_id: str
    filename: str
    title: str
    page_count: int
    chunk_count: int
    uploaded_at: str
    warnings: list[str]


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with source identity and similarity score."""

    paper_id: str
    paper_title: str
    filename: str
    page: int
    chunk_index: int
    content: str
    score: float

    def to_dict(self) -> dict:
        return {
            "paper_id": self.paper_id,
            "paper_title": self.paper_title,
            "filename": self.filename,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "score": round(float(self.score), 4),
        }


def _doc_to_chunk(doc: Document, score: float = 0.0) -> RetrievedChunk:
    meta = doc.metadata or {}
    return RetrievedChunk(
        paper_id=str(meta.get("paper_id", "")),
        paper_title=str(meta.get("paper_title", "Unknown Paper")),
        filename=str(meta.get("filename", "")),
        page=int(meta.get("page", 0)),
        chunk_index=int(meta.get("chunk_index", 0)),
        content=doc.page_content,
        score=float(score),
    )


class PaperVectorStore:
    """Manages a persistent LangChain FAISS index and paper metadata manifest."""

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings_instance = embeddings
        self._lock = threading.RLock()
        self._vector_store: FAISS | None = None
        self._papers: dict[str, PaperRecord] = {}

        self._settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._load_manifest()
        self._load_faiss_if_present()

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings_instance is None:
            self._embeddings_instance = FastEmbedEmbeddings(
                model_name=self._settings.embedding_model
            )
        return self._embeddings_instance

    def _load_manifest(self) -> None:
        manifest_path = self._settings.papers_manifest_path
        if not manifest_path.exists():
            self._papers = {}
            return
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._papers = {
                item["paper_id"]: PaperRecord(**item) for item in raw if "paper_id" in item
            }
        except (json.JSONDecodeError, TypeError, KeyError):
            self._papers = {}

    def _save_manifest(self) -> None:
        payload = [asdict(record) for record in self._papers.values()]
        self._settings.papers_manifest_path.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def _load_faiss_if_present(self) -> None:
        faiss_dir = self._settings.faiss_dir
        if (faiss_dir / "index.faiss").exists() and (faiss_dir / "index.pkl").exists():
            self._vector_store = FAISS.load_local(
                str(faiss_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )

    def _persist_faiss(self) -> None:
        faiss_dir = self._settings.faiss_dir
        if self._vector_store is None:
            if faiss_dir.exists():
                shutil.rmtree(faiss_dir)
            return
        faiss_dir.mkdir(parents=True, exist_ok=True)
        self._vector_store.save_local(str(faiss_dir))

    def list_papers(self) -> list[PaperRecord]:
        with self._lock:
            return list(self._papers.values())

    def get_paper(self, paper_id: str) -> PaperRecord | None:
        with self._lock:
            return self._papers.get(paper_id)

    def total_chunks(self) -> int:
        with self._lock:
            if self._vector_store is None:
                return 0
            return len(self._vector_store.docstore._dict)

    def add_paper(self, processed: ProcessedPaper) -> PaperRecord:
        """Index all chunks of a processed paper into FAISS and persist state."""
        if not processed.chunks:
            raise ValueError(f"Paper '{processed.filename}' has no chunks to index.")

        with self._lock:
            if self._vector_store is None:
                self._vector_store = FAISS.from_documents(processed.chunks, self.embeddings)
            else:
                self._vector_store.add_documents(processed.chunks)

            record = PaperRecord(
                paper_id=processed.paper_id,
                filename=processed.filename,
                title=processed.title,
                page_count=processed.page_count,
                chunk_count=len(processed.chunks),
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                warnings=processed.warnings,
            )
            self._papers[record.paper_id] = record
            self._persist_faiss()
            self._save_manifest()
            return record

    def remove_paper(self, paper_id: str) -> bool:
        """Delete a paper and rebuild the FAISS index from remaining chunks."""
        with self._lock:
            if paper_id not in self._papers:
                return False

            del self._papers[paper_id]
            if self._vector_store is not None:
                remaining_docs = [
                    doc
                    for doc in self._vector_store.docstore._dict.values()
                    if (doc.metadata or {}).get("paper_id") != paper_id
                ]
                if remaining_docs:
                    self._vector_store = FAISS.from_documents(remaining_docs, self.embeddings)
                else:
                    self._vector_store = None

            self._persist_faiss()
            self._save_manifest()
            return True

    def similarity_search(
        self,
        query: str,
        paper_ids: list[str] | None = None,
        k: int = 6,
    ) -> list[RetrievedChunk]:
        """Run FAISS similarity search, optionally constrained to selected paper IDs."""
        with self._lock:
            if self._vector_store is None or not query.strip():
                return []

            total = self.total_chunks()
            if total == 0:
                return []

            allowed = set(paper_ids) if paper_ids else None
            # Fetch a wider candidate pool before metadata filtering so filtered queries
            # still return up to k chunks when multiple papers are indexed.
            fetch_k = min(total, max(k * 4, 24)) if allowed else min(total, k)
            results = self._vector_store.similarity_search_with_score(query, k=fetch_k)

            chunks: list[RetrievedChunk] = []
            for doc, score in results:
                doc_pid = (doc.metadata or {}).get("paper_id")
                if allowed is not None and doc_pid not in allowed:
                    continue
                chunks.append(_doc_to_chunk(doc, score=score))
                if len(chunks) >= k:
                    break
            return chunks

    def retrieve_balanced_per_paper(
        self,
        query: str,
        paper_ids: list[str],
        k_per_paper: int = 4,
    ) -> list[RetrievedChunk]:
        """Retrieve up to k_per_paper chunks independently for each paper_id."""
        with self._lock:
            if self._vector_store is None or not paper_ids:
                return []

            collected: list[RetrievedChunk] = []
            for pid in paper_ids:
                if pid not in self._papers:
                    continue
                per_paper_hits = self.similarity_search(query, paper_ids=[pid], k=k_per_paper)
                if not per_paper_hits:
                    per_paper_hits = self.get_representative_chunks(pid, max_chunks=k_per_paper)
                collected.extend(per_paper_hits)
            return collected

    def get_representative_chunks(
        self,
        paper_id: str,
        max_chunks: int = 10,
        query_hint: str | None = None,
    ) -> list[RetrievedChunk]:
        """Select broad representative chunks for a paper (overview + semantic hits)."""
        with self._lock:
            if self._vector_store is None or paper_id not in self._papers:
                return []

            paper_docs = [
                doc
                for doc in self._vector_store.docstore._dict.values()
                if (doc.metadata or {}).get("paper_id") == paper_id
            ]
            if not paper_docs:
                return []

            paper_docs.sort(key=lambda d: int((d.metadata or {}).get("chunk_index", 0)))
            selected_by_idx: dict[int, RetrievedChunk] = {}

            # Always include the opening chunks (title, abstract, introduction).
            for doc in paper_docs[:3]:
                c = _doc_to_chunk(doc, score=0.0)
                selected_by_idx[c.chunk_index] = c

            # Include closing chunks (conclusion, limitations, future work).
            for doc in paper_docs[-2:]:
                c = _doc_to_chunk(doc, score=0.0)
                selected_by_idx[c.chunk_index] = c

            # Fill remaining budget with semantic hits targeting methodology & findings.
            semantic_query = (
                query_hint
                or "research problem objectives methodology dataset experiments results findings limitations conclusion"
            )
            for hit in self.similarity_search(semantic_query, paper_ids=[paper_id], k=max_chunks):
                if len(selected_by_idx) >= max_chunks:
                    break
                selected_by_idx.setdefault(hit.chunk_index, hit)

            # Backfill evenly if still under budget.
            if len(selected_by_idx) < min(max_chunks, len(paper_docs)):
                step = max(1, len(paper_docs) // max_chunks)
                for doc in paper_docs[::step]:
                    c = _doc_to_chunk(doc, score=0.0)
                    selected_by_idx.setdefault(c.chunk_index, c)
                    if len(selected_by_idx) >= max_chunks:
                        break

            return [selected_by_idx[idx] for idx in sorted(selected_by_idx)[:max_chunks]]
