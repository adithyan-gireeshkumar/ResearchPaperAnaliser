"""PDF text extraction, cleaning, metadata inference, and LangChain chunking."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_GENERIC_TITLES = {"", "untitled", "document", "microsoft word", "paper", "pdf"}


class PDFExtractionError(ValueError):
    """Raised when a PDF cannot be opened or contains no extractable text."""


@dataclass
class ProcessedPaper:
    """Result of parsing and chunking a single research paper PDF."""

    paper_id: str
    filename: str
    title: str
    page_count: int
    chunks: list[Document]
    warnings: list[str]


def clean_extracted_text(text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph boundaries."""
    if not text:
        return ""
    # Rejoin words hyphenated across line breaks (e.g., "architec-\nture" -> "architecture").
    cleaned = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse spaces/tabs within lines and limit consecutive blank lines.
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def infer_paper_title(raw_title: str | None, filename: str, first_page_text: str) -> str:
    """Determine a readable title from PDF metadata, first-page lines, or filename."""
    candidate = (raw_title or "").strip()
    if candidate.lower() not in _GENERIC_TITLES and len(candidate) >= 4:
        return re.sub(r"\s+", " ", candidate)

    for line in first_page_text.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if (
            len(stripped) >= 8
            and len(stripped) <= 180
            and not lower.startswith(("arxiv:", "http", "doi:", "proceedings", "preprint"))
            and not re.fullmatch(r"[\d\s.\-/]+", stripped)
        ):
            return re.sub(r"\s+", " ", stripped)

    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return stem or filename


def process_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    paper_id: str | None = None,
) -> ProcessedPaper:
    """Extract page-indexed text from PDF bytes and split it into LangChain Documents."""
    if not file_bytes:
        raise PDFExtractionError(f"Uploaded file '{filename}' is empty.")

    try:
        pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFExtractionError(f"Could not parse '{filename}' as a valid PDF: {exc}") from exc

    try:
        page_count = len(pdf_doc)
        if page_count == 0:
            raise PDFExtractionError(f"PDF '{filename}' contains 0 pages.")

        page_docs: list[tuple[int, str]] = []
        low_text_pages = 0
        for idx in range(page_count):
            raw_text = pdf_doc[idx].get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            if len(cleaned) < 30:
                low_text_pages += 1
            if cleaned:
                page_docs.append((idx + 1, cleaned))

        if not page_docs:
            raise PDFExtractionError(
                f"No extractable text found in '{filename}'. It may be a scanned/image-only PDF."
            )

        raw_meta_title = (pdf_doc.metadata or {}).get("title")
        title = infer_paper_title(raw_meta_title, filename, page_docs[0][1])
    finally:
        pdf_doc.close()

    warnings: list[str] = []
    if low_text_pages > 0:
        warnings.append(
            f"{low_text_pages} of {page_count} page(s) had little or no extractable text "
            "(possibly figures, tables, or scanned pages)."
        )

    assigned_id = paper_id or uuid.uuid4().hex[:12]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    chunk_counter = 0
    for page_num, page_text in page_docs:
        split_texts = splitter.split_text(page_text)
        for segment in split_texts:
            chunk_counter += 1
            chunks.append(
                Document(
                    page_content=segment,
                    metadata={
                        "paper_id": assigned_id,
                        "paper_title": title,
                        "filename": filename,
                        "page": page_num,
                        "total_pages": page_count,
                        "chunk_index": chunk_counter,
                    },
                )
            )

    return ProcessedPaper(
        paper_id=assigned_id,
        filename=filename,
        title=title,
        page_count=page_count,
        chunks=chunks,
        warnings=warnings,
    )
