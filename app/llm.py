"""Groq Llama LLM factory and configuration validation."""

from __future__ import annotations

from langchain_groq import ChatGroq

from app.config import Settings


class MissingApiKeyError(ValueError):
    """Raised when no Groq API key is configured for LLM inference."""


def build_chat_llm(
    settings: Settings,
    api_key_override: str | None = None,
    model_override: str | None = None,
    temperature: float = 0.2,
) -> ChatGroq:
    """Create a ChatGroq instance using the supplied or configured API key and Llama model."""
    api_key = (api_key_override or settings.groq_api_key or "").strip()
    if not api_key:
        raise MissingApiKeyError(
            "Groq API key is missing. Set GROQ_API_KEY in your environment/.env "
            "or enter it in the UI settings panel."
        )

    model_name = (model_override or settings.groq_model or "llama-3.3-70b-versatile").strip()
    return ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=temperature,
    )
