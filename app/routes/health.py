"""Health check endpoint."""
from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.models.schemas import HealthResponse
from app.rag import vector_store as vs_module

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    cfg = get_settings()
    try:
        stats = vs_module.get_document_stats(
            persist_dir=cfg.vector_db_path_resolved,
            api_key=cfg.gemini_api_key,
            embedding_model=cfg.embedding_model,
        )
        total_chunks = stats.get("total_chunks", 0)
        doc_count = len(stats.get("by_document", {}))
    except Exception:
        total_chunks = 0
        doc_count = 0

    return HealthResponse(
        status="ok",
        documents=doc_count,
        chunks=total_chunks,
        model=cfg.gemini_model,
    )
