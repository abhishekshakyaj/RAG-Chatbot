"""Chat routes.

POST /chat         — standard request/response
POST /chat/stream  — Server-Sent Events streaming
"""
from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.models.schemas import ChatRequest, ChatResponse, ChatResponseEnvelope
from app.services import generation as gen_svc
from app.services import retrieval as ret_svc
from app.services.conversation import get_conversation_store
from app.utils.logging import get_logger, get_request_id

router = APIRouter(tags=["chat"])
log = get_logger(__name__)


def _run_rag_pipeline(
    request: ChatRequest,
) -> tuple[ChatResponse, str]:
    """Shared pipeline: validate → retrieve → generate. Returns (response, conv_id)."""
    cfg = get_settings()
    store = get_conversation_store()

    # Resolve conversation ID
    conv_id = store.get_or_create(request.conversation_id)

    # Check documents exist
    from app.services.ingestion import list_documents
    if not list_documents():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents indexed. Please upload at least one document first.",
        )

    # Retrieve context
    retrieval_result = ret_svc.retrieve(
        query=request.message,
        conversation_id=conv_id,
        document_ids=request.document_ids or None,
    )

    # Determine debug mode
    show_debug = cfg.debug or request.debug

    # Generate
    chat_response = gen_svc.generate_answer(
        query=request.message,
        retrieval_result=retrieval_result,
        conversation_id=conv_id,
        show_debug=show_debug,
    )

    # Store conversation turn
    store.add_turn(conv_id, "user", request.message)
    store.add_turn(conv_id, "assistant", chat_response.answer)

    return chat_response, conv_id


@router.post("/chat", response_model=ChatResponseEnvelope)
async def chat(request: ChatRequest) -> ChatResponseEnvelope:
    """Standard chat endpoint — returns full answer at once."""
    rid = get_request_id()
    log.info("[%s] Chat: '%s'", rid, request.message[:80])

    try:
        chat_response, _ = _run_rag_pipeline(request)
    except HTTPException:
        raise
    except Exception as exc:
        log.error("[%s] Chat pipeline error: %s", rid, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    return ChatResponseEnvelope(data=chat_response)


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """
    Streaming chat endpoint — streams tokens as Server-Sent Events.

    Event types:
      {"type": "sources", "data": [...]}
      {"type": "token",   "data": "..."}
      {"type": "done",    "conversation_id": "..."}
      {"type": "error",   "data": "..."}
    """
    rid = get_request_id()
    log.info("[%s] Chat stream: '%s'", rid, request.message[:80])

    cfg = get_settings()
    store = get_conversation_store()
    conv_id = store.get_or_create(request.conversation_id)

    # Check documents exist
    from app.services.ingestion import list_documents
    if not list_documents():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents indexed. Please upload at least one document first.",
        )

    retrieval_result = ret_svc.retrieve(
        query=request.message,
        conversation_id=conv_id,
        document_ids=request.document_ids or None,
    )

    # Store user turn before streaming
    store.add_turn(conv_id, "user", request.message)

    async def event_generator():
        answer_parts = []
        async for chunk in gen_svc.stream_answer(
            query=request.message,
            retrieval_result=retrieval_result,
            conversation_id=conv_id,
        ):
            yield chunk
            # Accumulate tokens to store in history
            import json
            try:
                parsed = json.loads(chunk.removeprefix("data: ").strip())
                if parsed.get("type") == "token":
                    answer_parts.append(parsed["data"])
            except Exception:
                pass

        # Store assistant turn after streaming
        if answer_parts:
            store.add_turn(conv_id, "assistant", "".join(answer_parts))

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
