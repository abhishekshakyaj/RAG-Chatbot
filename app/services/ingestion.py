"""Document ingestion service.

Handles:
- File validation and sanitization
- Text extraction (PDF, TXT, MD, CSV, DOCX)
- Page-aware chunking with metadata
- Deduplication via content hash
- Vector store indexing
"""
from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.config import get_settings
from app.models.schemas import DocumentInfo, UploadResult
from app.rag import chunking, vector_store as vs_module
from app.utils.files import compute_sha256, sanitize_filename, validate_file
from app.utils.logging import get_logger

log = get_logger(__name__)

# ── In-process document registry ──────────────────────────────────────────────
# document_id -> DocumentInfo dict (also persisted to disk as JSON)
_document_registry: Dict[str, dict] = {}
_REGISTRY_PATH = Path("uploads") / ".registry.json"


def _load_registry() -> None:
    global _document_registry
    try:
        if _REGISTRY_PATH.exists():
            _document_registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
            log.info("Loaded document registry: %d documents", len(_document_registry))
    except Exception as exc:
        log.warning("Could not load document registry: %s", exc)
        _document_registry = {}


def _save_registry() -> None:
    try:
        _REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        _REGISTRY_PATH.write_text(
            json.dumps(_document_registry, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        log.error("Could not save document registry: %s", exc)


def _ensure_registry_loaded() -> None:
    global _document_registry
    if not _document_registry and _REGISTRY_PATH.exists():
        _load_registry()


def init_ingestion() -> None:
    """Called at startup — loads the registry."""
    _load_registry()


# ── Text extraction ────────────────────────────────────────────────────────────

def _extract_pdf(data: bytes) -> List[dict]:
    """Return list of {page, text} from PDF bytes."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"page": i, "text": text})

    # Detect scanned / image-only PDFs
    total_text = "".join(p["text"] for p in pages).strip()
    if not total_text:
        raise ValueError(
            "This PDF appears to be scanned or image-only and contains no extractable text."
        )
    return pages


def _extract_txt(data: bytes) -> List[dict]:
    text = data.decode("utf-8", errors="replace")
    return [{"page": 1, "text": text}]


def _extract_docx(data: bytes) -> List[dict]:
    try:
        import docx  # python-docx
    except ImportError:
        raise ImportError("python-docx is required to read .docx files. Install it with: pip install python-docx")

    doc = docx.Document(io.BytesIO(data))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    return [{"page": 1, "text": text}]


def extract_pages(filename: str, data: bytes) -> List[dict]:
    """Route extraction by file type. Returns [{page, text}, ...]."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(data)
    elif ext in (".txt", ".md", ".csv"):
        return _extract_txt(data)
    elif ext == ".docx":
        return _extract_docx(data)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ── Ingestion pipeline ─────────────────────────────────────────────────────────

def ingest_document(
    original_filename: str,
    file_content: bytes,
) -> UploadResult:
    """
    Full ingestion pipeline for a single uploaded file.

    Steps:
    1. Validate (type, size, magic bytes)
    2. Sanitize filename
    3. Hash for deduplication
    4. Extract text with page numbers
    5. Chunk with metadata
    6. Embed + store in ChromaDB
    7. Register document

    Returns UploadResult.
    """
    cfg = get_settings()

    # 1. Validate
    safe_name = sanitize_filename(original_filename)
    is_valid, err = validate_file(
        safe_name,
        file_content,
        cfg.allowed_extensions,
        cfg.max_file_size_bytes,
    )
    if not is_valid:
        raise ValueError(err)

    # 2. Deduplication check
    _ensure_registry_loaded()
    content_hash = compute_sha256(file_content)
    for existing in _document_registry.values():
        if existing.get("content_hash") == content_hash:
            log.info("Duplicate document detected (hash=%s), skipping.", content_hash[:16])
            return UploadResult(
                document_id=existing["document_id"],
                filename=existing["filename"],
                file_type=existing["file_type"],
                pages=existing.get("pages", 0),
                chunks=existing.get("chunks", 0),
                size_bytes=existing.get("size_bytes", 0),
                duplicate=True,
                message="Document already indexed (identical content).",
            )

    # 3. Extract text
    log.info("Extracting text from '%s'...", safe_name)
    pages = extract_pages(safe_name, file_content)
    total_pages = len(pages)
    log.info("Extracted %d pages from '%s'.", total_pages, safe_name)

    # 4. Save file to disk
    upload_path = cfg.upload_path / safe_name
    upload_path.write_bytes(file_content)

    # 5. Generate IDs
    document_id = str(uuid.uuid4())
    file_type = Path(safe_name).suffix.lower().lstrip(".")
    upload_ts = datetime.now(timezone.utc).isoformat()

    # 6. Chunk
    chunks = chunking.make_chunks(
        pages=pages,
        document_id=document_id,
        filename=safe_name,
        file_type=file_type,
        upload_timestamp=upload_ts,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if not chunks:
        raise ValueError("Document produced no text chunks — it may be empty.")

    chunk_ids = [c.metadata["chunk_id"] for c in chunks]

    # 7. Embed + store
    vs_module.add_documents(
        chunks=chunks,
        chunk_ids=chunk_ids,
        persist_dir=cfg.vector_db_path_resolved,
        api_key=cfg.gemini_api_key,
        embedding_model=cfg.embedding_model,
    )

    # 8. Register
    doc_record = {
        "document_id": document_id,
        "filename": safe_name,
        "file_type": file_type,
        "pages": total_pages,
        "chunks": len(chunks),
        "size_bytes": len(file_content),
        "content_hash": content_hash,
        "upload_timestamp": upload_ts,
        "status": "indexed",
    }
    _document_registry[document_id] = doc_record
    _save_registry()

    log.info(
        "Ingested '%s': document_id=%s, pages=%d, chunks=%d",
        safe_name, document_id, total_pages, len(chunks),
    )

    return UploadResult(
        document_id=document_id,
        filename=safe_name,
        file_type=file_type,
        pages=total_pages,
        chunks=len(chunks),
        size_bytes=len(file_content),
        duplicate=False,
        message=f"Successfully indexed {len(chunks)} chunks from {total_pages} page(s).",
    )


def list_documents() -> List[DocumentInfo]:
    """Return all registered documents."""
    _ensure_registry_loaded()
    result = []
    for doc_id, rec in _document_registry.items():
        try:
            result.append(DocumentInfo(**rec))
        except Exception as exc:
            log.warning("Skipping malformed registry entry %s: %s", doc_id, exc)
    return result


def delete_document(document_id: str) -> bool:
    """
    Delete a document from the registry, disk, and vector store.
    Returns True on success, raises if not found.
    """
    cfg = get_settings()
    _ensure_registry_loaded()

    if document_id not in _document_registry:
        return False

    rec = _document_registry[document_id]

    # Remove from vector store
    try:
        vs_module.delete_document(
            document_id=document_id,
            persist_dir=cfg.vector_db_path_resolved,
            api_key=cfg.gemini_api_key,
            embedding_model=cfg.embedding_model,
        )
    except Exception as exc:
        log.error("Vector store deletion failed for %s: %s", document_id, exc)
        raise

    # Remove from disk
    file_path = cfg.upload_path / rec.get("filename", "")
    if file_path.exists():
        try:
            file_path.unlink()
        except Exception as exc:
            log.warning("Could not remove file %s: %s", file_path, exc)

    # Remove from registry
    del _document_registry[document_id]
    _save_registry()

    log.info("Deleted document: %s (%s)", document_id, rec.get("filename"))
    return True


def get_document_by_id(document_id: str) -> Optional[dict]:
    _ensure_registry_loaded()
    return _document_registry.get(document_id)
