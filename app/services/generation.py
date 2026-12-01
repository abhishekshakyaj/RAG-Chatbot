"""LLM generation service.

Builds the grounded prompt from retrieval results,
calls Gemini, and parses the response with source citations.
"""
from __future__ import annotations

import time
from typing import AsyncIterator, List, Optional

import google.generativeai as genai

from app.config import get_settings
from app.models.schemas import ChatResponse, DebugInfo, Source
from app.rag.prompts import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE
from app.services.retrieval import RetrievalResult
from app.utils.logging import get_logger

log = get_logger(__name__)

_MAX_CONTEXT_CHARS = 24_000  # ~6k tokens — leave room for system + answer


def _build_context_block(result: RetrievalResult) -> str:
    """Format retrieved chunks into a numbered context block."""
    parts = []
    total = 0
    for i, (doc, sem_score) in enumerate(
        zip(result.chunks, result.semantic_scores), start=1
    ):
        meta = doc.metadata
        filename = meta.get("filename", "Unknown")
        page = meta.get("page_number", "?")
        header = f"[{i}] Source: {filename}, page {page} (relevance: {sem_score:.3f})"
        body = doc.page_content.strip()
        entry = f"{header}\n{body}"
        if total + len(entry) > _MAX_CONTEXT_CHARS:
            log.warning("Context limit reached at chunk %d — truncating.", i)
            break
        parts.append(entry)
        total += len(entry)
    return "\n\n---\n\n".join(parts)


def _extract_sources(result: RetrievalResult) -> List[Source]:
    """Build Source objects from retrieval results."""
    sources = []
    seen_ids: set[str] = set()
    for doc, sem_score, comb_score in zip(
        result.chunks, result.semantic_scores, result.combined_scores
    ):
        meta = doc.metadata
        chunk_id = meta.get("chunk_id", "")
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)
        snippet = doc.page_content.strip()
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."
        sources.append(
            Source(
                document_id=meta.get("document_id", ""),
                filename=meta.get("filename", "Unknown"),
                page=meta.get("page_number", 0),
                chunk_index=meta.get("chunk_index", 0),
                snippet=snippet,
                score=round(comb_score, 4),
                source_id=chunk_id,
            )
        )
    return sources


def generate_answer(
    query: str,
    retrieval_result: RetrievalResult,
    conversation_id: str,
    show_debug: bool = False,
) -> ChatResponse:
    """Generate a grounded answer from Gemini and build the ChatResponse."""
    cfg = get_settings()
    genai.configure(api_key=cfg.gemini_api_key)
    model = genai.GenerativeModel(cfg.gemini_model)

    t0 = time.perf_counter()

    if retrieval_result.chunks:
        context_block = _build_context_block(retrieval_result)
    else:
        context_block = "No relevant documents found in the knowledge base."

    user_message = RAG_USER_TEMPLATE.format(
        context=context_block,
        question=query,
    )

    # Send system prompt + user message
    full_prompt = RAG_SYSTEM_PROMPT + "\n\n" + user_message

    try:
        response = model.generate_content(full_prompt)
        answer = (response.text or "").strip()
    except Exception as exc:
        log.error("Gemini generation failed: %s", exc)
        raise RuntimeError(f"LLM generation error: {exc}") from exc

    generation_ms = (time.perf_counter() - t0) * 1000

    sources = _extract_sources(retrieval_result)

    debug_info: Optional[DebugInfo] = None
    if show_debug:
        latency = dict(retrieval_result.latency_ms)
        latency["generation"] = generation_ms
        debug_info = DebugInfo(
            original_query=retrieval_result.original_query,
            rewritten_query=retrieval_result.rewritten_query,
            query_was_rewritten=retrieval_result.was_rewritten,
            retrieved_chunks=len(retrieval_result.chunks),
            reranked_chunks=len(retrieval_result.chunks),
            final_chunks=len(retrieval_result.chunks),
            retrieval_scores=retrieval_result.semantic_scores,
            rerank_scores=retrieval_result.combined_scores,
            latency_ms=latency,
        )

    return ChatResponse(
        answer=answer,
        sources=sources,
        conversation_id=conversation_id,
        debug_info=debug_info,
    )


async def stream_answer(
    query: str,
    retrieval_result: RetrievalResult,
    conversation_id: str,
) -> AsyncIterator[str]:
    """
    Stream answer tokens as Server-Sent Events (SSE) data lines.

    Yields strings in SSE format:
      data: <json>\n\n
    """
    import json
    import asyncio

    cfg = get_settings()
    genai.configure(api_key=cfg.gemini_api_key)
    model = genai.GenerativeModel(cfg.gemini_model)

    if retrieval_result.chunks:
        context_block = _build_context_block(retrieval_result)
    else:
        context_block = "No relevant documents found in the knowledge base."

    full_prompt = (
        RAG_SYSTEM_PROMPT
        + "\n\n"
        + RAG_USER_TEMPLATE.format(context=context_block, question=query)
    )

    sources = _extract_sources(retrieval_result)

    # Send sources first
    sources_payload = [s.model_dump() for s in sources]
    yield f"data: {json.dumps({'type': 'sources', 'data': sources_payload})}\n\n"

    # Stream tokens
    try:
        response = model.generate_content(full_prompt, stream=True)
        for chunk in response:
            try:
                token = chunk.text
            except ValueError:
                token = ""
            if token:
                yield f"data: {json.dumps({'type': 'token', 'data': token})}\n\n"
                await asyncio.sleep(0)  # yield control to event loop
    except Exception as exc:
        log.error("Streaming generation error: %s", exc)
        yield f"data: {json.dumps({'type': 'error', 'data': str(exc)})}\n\n"

    # Signal done
    yield f"data: {json.dumps({'type': 'done', 'conversation_id': conversation_id})}\n\n"
