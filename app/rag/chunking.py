"""Intelligent document chunking with full metadata preservation."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.utils.logging import get_logger

log = get_logger(__name__)


def make_chunks(
    pages: List[dict],          # [{"page": int, "text": str}]
    document_id: str,
    filename: str,
    file_type: str,
    upload_timestamp: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """
    Split a list of page dicts into LangChain Document chunks.

    Each chunk carries full metadata:
      - document_id, filename, file_type
      - page_number (1-indexed)
      - chunk_index (within the document)
      - chunk_id (unique: doc_id::page::idx)
      - upload_timestamp
      - source (human-readable)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks: List[Document] = []
    global_idx = 0

    for page_data in pages:
        page_num = page_data.get("page", 1)
        text = (page_data.get("text") or "").strip()
        if not text:
            continue

        page_chunks = splitter.create_documents(
            texts=[text],
            metadatas=[
                {
                    "document_id": document_id,
                    "filename": filename,
                    "file_type": file_type,
                    "page_number": page_num,
                    "upload_timestamp": upload_timestamp,
                    "source": f"{filename} (page {page_num})",
                }
            ],
        )

        for local_idx, chunk in enumerate(page_chunks):
            chunk_id = f"{document_id}::{page_num}::{local_idx}"
            chunk.metadata["chunk_index"] = global_idx
            chunk.metadata["local_chunk_index"] = local_idx
            chunk.metadata["chunk_id"] = chunk_id
            all_chunks.append(chunk)
            global_idx += 1

    log.info(
        "Chunked document '%s' -> %d chunks (size=%d, overlap=%d)",
        filename,
        len(all_chunks),
        chunk_size,
        chunk_overlap,
    )
    return all_chunks
