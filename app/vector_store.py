"""FAISS vector store management and paper registry persistence."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.pdf_processor import ProcessedPaper

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class HashNgramEmbeddings(Embeddings):
    """Lightweight L2-normalized dense embeddings using word and subword feature hashing."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _hash_feature(self, feature: str, weight: float, vec: np.ndarray) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        for idx, token in enumerate(tokens):
            self._hash_feature(f"w:{token}", 1.5, vec)
            if idx + 1 < len(tokens):
                self._hash_feature(f"b:{token}_{tokens[idx + 1]}", 1.0, vec)
            if len(token) >= 4:
                for pos in range(len(token) - 2):
                    self._hash_feature(f"c:{token[pos : pos + 3]}", 0.4, vec)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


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


def _normalize_vectors(vectors: list[list[float]]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class PaperVectorStore:
    """Manages a persistent FAISS index and paper metadata manifest."""

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings_instance = embeddings
        self._lock = threading.RLock()
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[Document] = []
        self._papers: dict[str, PaperRecord] = {}

        self._settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._load_manifest()
        self._load_faiss_if_present()

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings_instance is None:
            if self._settings.embedding_provider == "fastembed":
                from langchain_community.embeddings import FastEmbedEmbeddings

                self._embeddings_instance = FastEmbedEmbeddings(
                    model_name=self._settings.embedding_model
                )
            else:
                self._embeddings_instance = HashNgramEmbeddings()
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
        index_path = faiss_dir / "index.faiss"
        docs_path = faiss_dir / "documents.json"
        if not (index_path.exists() and docs_path.exists()):
            return
        try:
            self._index = faiss.read_index(str(index_path))
            raw_docs = json.loads(docs_path.read_text(encoding="utf-8"))
            self._documents = [
                Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
                for item in raw_docs
            ]
        except Exception:
            self._index = None
            self._documents = []

    def _persist_faiss(self) -> None:
        faiss_dir = self._settings.faiss_dir
        if self._index is None or not self._documents:
            if faiss_dir.exists():
                shutil.rmtree(faiss_dir)
            return
        faiss_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(faiss_dir / "index.faiss"))
        serialized_docs = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in self._documents
        ]
        (faiss_dir / "documents.json").write_text(
            json.dumps(serialized_docs), encoding="utf-8"
        )

    def _rebuild_index_from_documents(self, docs: list[Document]) -> None:
        if not docs:
            self._index = None
            self._documents = []
            return
        matrix = _normalize_vectors(
            self.embeddings.embed_documents([doc.page_content for doc in docs])
        )
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._index = index
        self._documents = list(docs)

    def list_papers(self) -> list[PaperRecord]:
        with self._lock:
            return list(self._papers.values())

    def get_paper(self, paper_id: str) -> PaperRecord | None:
        with self._lock:
            return self._papers.get(paper_id)

    def total_chunks(self) -> int:
        with self._lock:
            return len(self._documents)

    def add_paper(self, processed: ProcessedPaper) -> PaperRecord:
        """Index all chunks of a processed paper into FAISS and persist state."""
        if not processed.chunks:
            raise ValueError(f"Paper '{processed.filename}' has no chunks to index.")

        with self._lock:
            matrix = _normalize_vectors(
                self.embeddings.embed_documents([c.page_content for c in processed.chunks])
            )
            if self._index is None:
                self._index = faiss.IndexFlatIP(matrix.shape[1])
            self._index.add(matrix)
            self._documents.extend(processed.chunks)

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
            remaining_docs = [
                doc
                for doc in self._documents
                if (doc.metadata or {}).get("paper_id") != paper_id
            ]
            self._rebuild_index_from_documents(remaining_docs)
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
            if self._index is None or not self._documents or not query.strip():
                return []

            total = len(self._documents)
            allowed = set(paper_ids) if paper_ids else None
            fetch_k = min(total, max(k * 4, 24)) if allowed else min(total, k)

            query_vec = _normalize_vectors([self.embeddings.embed_query(query)])
            scores, indices = self._index.search(query_vec, fetch_k)

            chunks: list[RetrievedChunk] = []
            for score, doc_idx in zip(scores[0], indices[0]):
                if doc_idx < 0 or doc_idx >= total:
                    continue
                doc = self._documents[doc_idx]
                doc_pid = (doc.metadata or {}).get("paper_id")
                if allowed is not None and doc_pid not in allowed:
                    continue
                chunks.append(_doc_to_chunk(doc, score=float(score)))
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
            if self._index is None or not paper_ids:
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
            if self._index is None or paper_id not in self._papers:
                return []

            paper_docs = [
                doc
                for doc in self._documents
                if (doc.metadata or {}).get("paper_id") == paper_id
            ]
            if not paper_docs:
                return []

            paper_docs.sort(key=lambda d: int((d.metadata or {}).get("chunk_index", 0)))
            selected_by_idx: dict[int, RetrievedChunk] = {}

            for doc in paper_docs[:3]:
                c = _doc_to_chunk(doc, score=0.0)
                selected_by_idx[c.chunk_index] = c

            for doc in paper_docs[-2:]:
                c = _doc_to_chunk(doc, score=0.0)
                selected_by_idx[c.chunk_index] = c

            semantic_query = (
                query_hint
                or "research problem objectives methodology dataset experiments results findings limitations conclusion"
            )
            for hit in self.similarity_search(semantic_query, paper_ids=[paper_id], k=max_chunks):
                if len(selected_by_idx) >= max_chunks:
                    break
                selected_by_idx.setdefault(hit.chunk_index, hit)

            if len(selected_by_idx) < min(max_chunks, len(paper_docs)):
                step = max(1, len(paper_docs) // max_chunks)
                for doc in paper_docs[::step]:
                    c = _doc_to_chunk(doc, score=0.0)
                    selected_by_idx.setdefault(c.chunk_index, c)
                    if len(selected_by_idx) >= max_chunks:
                        break

            return [selected_by_idx[idx] for idx in sorted(selected_by_idx)[:max_chunks]]
