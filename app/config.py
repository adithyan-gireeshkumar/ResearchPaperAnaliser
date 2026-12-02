"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

AVAILABLE_GROQ_MODELS: tuple[str, ...] = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
)


def _default_data_dir() -> Path:
    explicit = os.getenv("DATA_DIR", "").strip()
    if explicit:
        return Path(explicit)
    # Serverless platforms such as Vercel mount the app directory read-only;
    # fall back to the writable /tmp directory automatically.
    if os.getenv("VERCEL") or not os.access(Path.cwd(), os.W_OK):
        return Path(tempfile.gettempdir()) / "research_paper_assistant"
    return Path("data")


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Research Paper Assistant."""

    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    )
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    )
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "200")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "6")))
    data_dir: Path = field(default_factory=_default_data_dir)

    @property
    def faiss_dir(self) -> Path:
        return self.data_dir / "faiss_index"

    @property
    def papers_manifest_path(self) -> Path:
        return self.data_dir / "papers.json"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"
