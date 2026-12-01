"""Document management routes.

POST   /upload              — upload & index one or more documents
GET    /documents           — list all indexed documents
DELETE /documents/{doc_id}  — delete a document and its vectors
"""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.models.schemas import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    UploadResponse,
    UploadResult,
)
from app.services import ingestion as ingestion_svc
from app.utils.logging import get_logger, get_request_id

router = APIRouter(tags=["documents"])
log = get_logger(__name__)


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_200_OK)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Upload and index a single document."""
    rid = get_request_id()
    log.info("[%s] Upload request: %s (%s)", rid, file.filename, file.content_type)

    content = await file.read()
    try:
        result: UploadResult = ingestion_svc.ingest_document(
            original_filename=file.filename or "upload",
            file_content=content,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        log.error("[%s] Ingestion error: %s", rid, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed. Please try again.",
        )

    return UploadResponse(data=result)


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    """Return all indexed documents with metadata."""
    docs: List[DocumentInfo] = ingestion_svc.list_documents()
    return DocumentListResponse(data=docs, total=len(docs))


@router.delete("/documents/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str) -> DeleteResponse:
    """Delete a document and all its vector embeddings."""
    rid = get_request_id()
    log.info("[%s] Delete request for document_id=%s", rid, document_id)

    try:
        found = ingestion_svc.delete_document(document_id)
    except Exception as exc:
        log.error("[%s] Delete error: %s", rid, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document.",
        )

    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    return DeleteResponse(data={"deleted_id": document_id})
