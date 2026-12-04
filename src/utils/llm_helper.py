"""
Embedding and LLM Factory Helpers.
Provides singleton FastEmbed text embedding generation and OpenAI-compatible
chat model initialization configured from application settings.
"""

from __future__ import annotations

import logging
from typing import Sequence

from fastembed import TextEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from src.core.config import settings

logger = logging.getLogger("src.utils.llm_helper")

_embedding_instance: TextEmbedding | None = None


def get_embedding_model() -> TextEmbedding:
    """Returns singleton local FastEmbed model (CPU ONNX, zero external service required)."""
    global _embedding_instance
    if _embedding_instance is None:
        logger.info("Initializing FastEmbed embedding model: %s", settings.embedding_model)
        _embedding_instance = TextEmbedding(model_name=settings.embedding_model)
    return _embedding_instance


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Generates dense vector embeddings using local FastEmbed."""
    model = get_embedding_model()
    return [vec.tolist() for vec in model.embed(list(texts))]


def embed_query(query: str) -> list[float]:
    """Generates a dense vector embedding for a single text query."""
    return embed_texts([query])[0]


def get_llm(
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel | None:
    """
    Returns an OpenAI-compatible Chat model instance configured directly
    from environment settings (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE).
    """
    key = (api_key or settings.llm_api_key or "").strip()
    b_url = (base_url or settings.llm_base_url or "").strip() or None
    model_name = (model or settings.llm_model or "").strip()
    effective_temp = settings.llm_temperature if temperature is None else temperature

    if not key and not b_url:
        logger.warning("No LLM API key or base URL configured (LLM_API_KEY / LLM_BASE_URL).")
        return None

    if not model_name:
        logger.warning("No LLM model configured (LLM_MODEL).")
        return None

    return ChatOpenAI(
        api_key=key or "local",
        base_url=b_url,
        model=model_name,
        temperature=effective_temp,
        timeout=30.0,
    )
