"""Google Generative AI embeddings wrapper with retry and batch support."""
from __future__ import annotations

from functools import lru_cache
from typing import List

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.utils.logging import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embeddings(api_key: str, model: str) -> GoogleGenerativeAIEmbeddings:
    """Return a cached embeddings instance."""
    log.info("Initialising embeddings model: %s", model)
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key,
        task_type="retrieval_document",
    )


def get_query_embeddings(api_key: str, model: str) -> GoogleGenerativeAIEmbeddings:
    """Return embeddings configured for query embedding (different task type)."""
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=api_key,
        task_type="retrieval_query",
    )
