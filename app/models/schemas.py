"""Pydantic schemas for all API request / response models."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from datetime import datetime

from pydantic import BaseModel, Field


# ── Shared envelope ────────────────────────────────────────────────────────────

class ErrorDetail(BaseModel):
    code: str
    message: str


class APIError(BaseModel):
    success: bool = False
    error: ErrorDetail


# ── Document models ────────────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    file_type: str
    pages: int
    chunks: int
    size_bytes: int
    content_hash: str
    upload_timestamp: str
    status: str = "indexed"


class UploadResult(BaseModel):
    document_id: str
    filename: str
    file_type: str
    pages: int
    chunks: int
    size_bytes: int
    duplicate: bool = False
    message: str = ""


class UploadResponse(BaseModel):
    success: bool = True
    data: UploadResult


class DocumentListResponse(BaseModel):
    success: bool = True
    data: List[DocumentInfo]
    total: int


class DeleteResponse(BaseModel):
    success: bool = True
    data: Dict[str, str]


# ── Source / Citation models ───────────────────────────────────────────────────

class Source(BaseModel):
    document_id: str
    filename: str
    page: int
    chunk_index: int
    snippet: str          # short excerpt shown in source card
    score: float          # retrieval / rerank score
    source_id: str        # unique chunk identifier


# ── Debug info (only sent when DEBUG=true) ─────────────────────────────────────

class DebugInfo(BaseModel):
    original_query: str
    rewritten_query: Optional[str] = None
    query_was_rewritten: bool = False
    retrieved_chunks: int = 0
    reranked_chunks: int = 0
    final_chunks: int = 0
    retrieval_scores: List[float] = Field(default_factory=list)
    rerank_scores: List[float] = Field(default_factory=list)
    latency_ms: Dict[str, float] = Field(default_factory=dict)


# ── Chat models ────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: Optional[str] = None
    document_ids: Optional[List[str]] = None   # restrict to specific docs
    debug: bool = False                         # per-request debug override


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    conversation_id: str
    debug_info: Optional[DebugInfo] = None


class ChatResponseEnvelope(BaseModel):
    success: bool = True
    data: ChatResponse


# ── Health model ───────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    success: bool = True
    status: str = "ok"
    documents: int = 0
    chunks: int = 0
    vector_db: str = "faiss"
    model: str = ""
    version: str = "2.0.0"
