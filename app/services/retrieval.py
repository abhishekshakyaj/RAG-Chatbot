"""Retrieval service.

Pipeline:
  1. Query rewriting (for follow-up questions)
  2. Similarity search (ChromaDB, top_k candidates)
  3. Hybrid reranking (semantic score + lexical overlap)
  4. Context deduplication
  5. Final context selection (final_k chunks)
"""
from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Tuple

import google.generativeai as genai
from langchain_core.documents import Document

from app.config import get_settings
from app.rag import vector_store as vs_module
from app.rag.prompts import QUERY_REWRITE_PROMPT
from app.utils.logging import get_logger

log = get_logger(__name__)


# ── Query rewriting ────────────────────────────────────────────────────────────

def _should_rewrite(query: str, has_history: bool) -> bool:
    """Heuristic: rewrite only when there's history and the query seems incomplete."""
    if not has_history:
        return False
    q = query.strip()
    # Short queries with pronouns or vague references are candidates
    vague_patterns = [
        r"\b(it|they|this|that|he|she|them|those|these|its|their)\b",
        r"^(what about|and|but|also|how about|same for|tell me more|explain|why)\b",
        r"^.{1,30}$",  # very short query
    ]
    return any(re.search(p, q, re.IGNORECASE) for p in vague_patterns)


def rewrite_query(query: str, history_text: str, api_key: str, model_name: str) -> str:
    """Use Gemini to rewrite a follow-up query into a standalone query."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)
        prompt = QUERY_REWRITE_PROMPT.format(history=history_text, question=query)
        response = model.generate_content(prompt)
        rewritten = (response.text or "").strip()
        # Safety: if rewrite is empty or same, use original
        if not rewritten or len(rewritten) < 3:
            return query
        log.info("Query rewritten: '%s' -> '%s'", query[:80], rewritten[:80])
        return rewritten
    except Exception as exc:
        log.warning("Query rewrite failed (%s), using original.", exc)
        return query


# ── Lexical scoring ────────────────────────────────────────────────────────────

def _lexical_score(query: str, text: str) -> float:
    """Simple term-overlap score (BM25-lite heuristic, 0-1)."""
    query_terms = set(re.findall(r"\w+", query.lower()))
    text_terms = set(re.findall(r"\w+", text.lower()))
    if not query_terms:
        return 0.0
    overlap = len(query_terms & text_terms)
    return overlap / len(query_terms)


# ── Reranking ─────────────────────────────────────────────────────────────────

def rerank(
    query: str,
    candidates: List[Tuple[Document, float]],
    final_k: int,
) -> List[Tuple[Document, float, float]]:
    """
    Rerank candidates using a hybrid score:
      combined = 0.7 * semantic_score + 0.3 * lexical_score

    Returns list of (Document, semantic_score, combined_score) sorted descending.
    """
    scored: List[Tuple[Document, float, float]] = []
    for doc, semantic_score in candidates:
        lexical = _lexical_score(query, doc.page_content)
        combined = 0.7 * semantic_score + 0.3 * lexical
        scored.append((doc, semantic_score, combined))

    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:final_k]


# ── Deduplication ──────────────────────────────────────────────────────────────

def deduplicate(
    candidates: List[Tuple[Document, float, float]],
    similarity_threshold: float = 0.92,
) -> List[Tuple[Document, float, float]]:
    """Remove near-duplicate chunks (same content hash prefix)."""
    seen_prefixes: set[str] = set()
    unique = []
    for doc, sem, comb in candidates:
        # Use first 200 chars as fingerprint
        prefix = doc.page_content[:200].strip().lower()
        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            unique.append((doc, sem, comb))
    return unique


# ── Main retrieval pipeline ────────────────────────────────────────────────────

class RetrievalResult:
    __slots__ = (
        "chunks", "semantic_scores", "combined_scores",
        "original_query", "rewritten_query", "was_rewritten",
        "latency_ms",
    )

    def __init__(self) -> None:
        self.chunks: List[Document] = []
        self.semantic_scores: List[float] = []
        self.combined_scores: List[float] = []
        self.original_query: str = ""
        self.rewritten_query: str = ""
        self.was_rewritten: bool = False
        self.latency_ms: Dict[str, float] = {}


def retrieve(
    query: str,
    conversation_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
) -> RetrievalResult:
    """
    Full retrieval pipeline: rewrite → search → rerank → deduplicate.
    """
    cfg = get_settings()
    result = RetrievalResult()
    result.original_query = query

    # ── 1. Query rewriting ─────────────────────────────────────────────────────
    t0 = time.perf_counter()
    effective_query = query

    if conversation_id:
        from app.services.conversation import get_conversation_store
        store = get_conversation_store()
        has_history = store.is_follow_up(conversation_id)

        if _should_rewrite(query, has_history):
            history_text = store.get_history_text(conversation_id)
            effective_query = rewrite_query(
                query, history_text,
                cfg.gemini_api_key, cfg.gemini_model,
            )
            result.was_rewritten = (effective_query != query)

    result.rewritten_query = effective_query
    result.latency_ms["query_rewrite"] = (time.perf_counter() - t0) * 1000

    # ── 2. Similarity search ───────────────────────────────────────────────────
    t1 = time.perf_counter()
    candidates = vs_module.similarity_search_with_scores(
        query=effective_query,
        k=cfg.rerank_top_k,
        persist_dir=cfg.vector_db_path_resolved,
        api_key=cfg.gemini_api_key,
        embedding_model=cfg.embedding_model,
        filter_document_ids=document_ids,
    )
    result.latency_ms["similarity_search"] = (time.perf_counter() - t1) * 1000
    log.info("Retrieved %d candidates for query: '%s'", len(candidates), effective_query[:80])

    if not candidates:
        return result

    # ── 3. Reranking ───────────────────────────────────────────────────────────
    t2 = time.perf_counter()
    reranked = rerank(effective_query, candidates, final_k=cfg.final_k * 2)
    result.latency_ms["reranking"] = (time.perf_counter() - t2) * 1000

    # ── 4. Deduplication ───────────────────────────────────────────────────────
    deduped = deduplicate(reranked)

    # ── 5. Select final_k ─────────────────────────────────────────────────────
    final = deduped[: cfg.final_k]

    result.chunks = [item[0] for item in final]
    result.semantic_scores = [item[1] for item in final]
    result.combined_scores = [item[2] for item in final]

    log.info(
        "Final context: %d chunks (reranked from %d, deduped from %d)",
        len(result.chunks), len(reranked), len(deduped),
    )
    return result
