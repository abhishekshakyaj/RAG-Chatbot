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
from app.main import app, create_app

__all__ = ["app", "create_app"]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
