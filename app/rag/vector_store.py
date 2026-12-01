"""FAISS-based persistent vector store abstraction.

Uses langchain_community's FAISS wrapper with local pickle/index persistence.
This module is the ONLY place in the codebase that knows about FAISS.
Swap this file to use a different vector database without touching any other code.
"""
from __future__ import annotations

import json
import os
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.rag.embeddings import get_embeddings
from app.utils.logging import get_logger

log = get_logger(__name__)

_lock = threading.Lock()
_faiss_store: Optional[FAISS] = None
_store_path: Optional[Path] = None

FAISS_INDEX_NAME = "rag_index"
METADATA_FILE = "metadata.json"


def _get_paths(persist_dir: str) -> Tuple[Path, Path]:
    base = Path(persist_dir)
    base.mkdir(parents=True, exist_ok=True)
    return base, base / METADATA_FILE


def _load_store(persist_dir: str, api_key: str, embedding_model: str) -> Optional[FAISS]:
    base, _ = _get_paths(persist_dir)
    index_file = base / f"{FAISS_INDEX_NAME}.faiss"
    if index_file.exists():
        try:
            embeddings = get_embeddings(api_key, embedding_model)
            store = FAISS.load_local(
                str(base),
                embeddings,
                index_name=FAISS_INDEX_NAME,
                allow_dangerous_deserialization=True,
            )
            log.info("Loaded FAISS index from %s", base)
            return store
        except Exception as exc:
            log.warning("Could not load FAISS index: %s — starting fresh.", exc)
    return None


def _save_store(store: FAISS, persist_dir: str) -> None:
    base = Path(persist_dir)
    store.save_local(str(base), index_name=FAISS_INDEX_NAME)


def get_vector_store(persist_dir: str, api_key: str, embedding_model: str) -> Optional[FAISS]:
    global _faiss_store, _store_path
    with _lock:
        if _faiss_store is None:
            _store_path = Path(persist_dir)
            _faiss_store = _load_store(persist_dir, api_key, embedding_model)
    return _faiss_store


# ── High-level operations ──────────────────────────────────────────────────────

def add_documents(
    chunks: List[Document],
    chunk_ids: List[str],
    persist_dir: str,
    api_key: str,
    embedding_model: str,
) -> None:
    """Embed and store document chunks."""
    global _faiss_store

    if not chunks:
        return

    log.info("Embedding %d chunks...", len(chunks))
    embeddings = get_embeddings(api_key, embedding_model)

    with _lock:
        if _faiss_store is None:
            # First time — create store
            _faiss_store = FAISS.from_documents(chunks, embeddings)
        else:
            # Merge into existing store
            new_store = FAISS.from_documents(chunks, embeddings)
            _faiss_store.merge_from(new_store)

        _save_store(_faiss_store, persist_dir)
    log.info("Stored %d chunks; FAISS index saved.", len(chunks))


def similarity_search_with_scores(
    query: str,
    k: int,
    persist_dir: str,
    api_key: str,
    embedding_model: str,
    filter_document_ids: Optional[List[str]] = None,
) -> List[Tuple[Document, float]]:
    """Return top-k (Document, score) pairs for *query*."""
    store = get_vector_store(persist_dir, api_key, embedding_model)
    if store is None:
        return []

    try:
        # Retrieve more candidates when filtering so we can post-filter
        fetch_k = k * 3 if filter_document_ids else k
        results = store.similarity_search_with_relevance_scores(query, k=fetch_k)

        if filter_document_ids:
            results = [
                (doc, score)
                for doc, score in results
                if doc.metadata.get("document_id") in filter_document_ids
            ]
            results = results[:k]

        return results
    except Exception as exc:
        log.error("Similarity search failed: %s", exc)
        return []


def delete_document(
    document_id: str,
    persist_dir: str,
    api_key: str,
    embedding_model: str,
) -> int:
    """
    Delete all chunks for a document from FAISS.
    Returns number of deleted chunks.

    Note: FAISS doesn't support granular deletion natively.
    We rebuild the index without the deleted document's chunks.
    """
    global _faiss_store

    store = get_vector_store(persist_dir, api_key, embedding_model)
    if store is None:
        return 0

    with _lock:
        # Get all docs from the store
        docstore = store.docstore
        index_to_id = store.index_to_docstore_id

        ids_to_keep = []
        docs_to_keep = []
        deleted = 0

        for idx, doc_id in index_to_id.items():
            doc = docstore.search(doc_id)
            if doc is None:
                continue
            if doc.metadata.get("document_id") == document_id:
                deleted += 1
            else:
                ids_to_keep.append(doc_id)
                docs_to_keep.append(doc)

        if deleted == 0:
            log.warning("No chunks found for document_id=%s", document_id)
            return 0

        # Rebuild store without deleted docs
        if docs_to_keep:
            embeddings = get_embeddings(api_key, embedding_model)
            _faiss_store = FAISS.from_documents(docs_to_keep, embeddings)
        else:
            _faiss_store = None

        # Save updated (or empty) index
        if _faiss_store:
            _save_store(_faiss_store, persist_dir)
        else:
            # Remove index files
            base = Path(persist_dir)
            for f in base.glob(f"{FAISS_INDEX_NAME}*"):
                f.unlink(missing_ok=True)

    log.info("Deleted %d chunks for document_id=%s", deleted, document_id)
    return deleted


def get_document_stats(
    persist_dir: str,
    api_key: str,
    embedding_model: str,
) -> Dict[str, Any]:
    """Return {document_id: chunk_count} mapping."""
    store = get_vector_store(persist_dir, api_key, embedding_model)
    if store is None:
        return {"total_chunks": 0, "by_document": {}}

    stats: Dict[str, int] = {}
    try:
        docstore = store.docstore
        index_to_id = store.index_to_docstore_id
        for _, doc_id in index_to_id.items():
            doc = docstore.search(doc_id)
            if doc is None:
                continue
            did = doc.metadata.get("document_id", "unknown")
            stats[did] = stats.get(did, 0) + 1
        return {"total_chunks": len(index_to_id), "by_document": stats}
    except Exception as exc:
        log.warning("Could not compute stats: %s", exc)
        return {"total_chunks": 0, "by_document": {}}


def get_all_document_metadata(
    persist_dir: str,
    api_key: str,
    embedding_model: str,
) -> List[Dict[str, Any]]:
    """Return one metadata dict per unique document_id."""
    store = get_vector_store(persist_dir, api_key, embedding_model)
    if store is None:
        return []

    seen: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}
    try:
        docstore = store.docstore
        index_to_id = store.index_to_docstore_id
        for _, doc_id in index_to_id.items():
            doc = docstore.search(doc_id)
            if doc is None:
                continue
            did = doc.metadata.get("document_id", "unknown")
            counts[did] = counts.get(did, 0) + 1
            if did not in seen:
                seen[did] = dict(doc.metadata)
        for did, meta in seen.items():
            meta["chunks"] = counts[did]
        return list(seen.values())
    except Exception as exc:
        log.warning("Could not retrieve metadata: %s", exc)
        return []
