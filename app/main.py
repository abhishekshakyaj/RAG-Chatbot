"""
Chat-with-PDF — FastAPI application entrypoint.

Architecture:
  app/config.py         — centralised settings
  app/routes/           — HTTP route handlers
  app/services/         — business logic (ingestion, retrieval, generation)
  app/rag/              — RAG primitives (chunking, embeddings, vector store)
  app/models/schemas.py — Pydantic models
  app/utils/            — logging, file utilities
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routes import chat, documents, health
from app.services.ingestion import init_ingestion
from app.utils.logging import get_logger, set_request_id

log = get_logger(__name__)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_settings()
    log.info("=" * 60)
    log.info("Chat-with-PDF RAG v2.0 starting…")
    log.info("Model:      %s", cfg.gemini_model)
    log.info("Embeddings: %s", cfg.embedding_model)
    log.info("Vector DB:  %s", cfg.vector_db_path_resolved)
    log.info("Debug mode: %s", cfg.debug)
    log.info("=" * 60)

    # Load document registry
    init_ingestion()

    yield

    log.info("Chat-with-PDF RAG v2.0 shut down.")


# ── App factory ────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    cfg = get_settings()

    app = FastAPI(
        title="Chat-with-PDF — RAG Chatbot",
        description="Production-quality RAG chatbot powered by Gemini + FAISS",
        version="2.0.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request ID middleware
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = str(uuid.uuid4())[:8]
        set_request_id(rid)
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    # Static files
    static_dir = Path("static")
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Routes
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)

    # Serve frontend
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        p = Path("static/index.html")
        if p.exists():
            return HTMLResponse(p.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Chat-with-PDF RAG v2.0</h1><p>Static files not found.</p>")

    return app


app = create_app()
