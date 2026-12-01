"""Centralized configuration — reads from environment / .env file."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Gemini / Google AI ─────────────────────────────────────────────────────
    gemini_api_key: str
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "models/gemini-embedding-001"

    # ── RAG pipeline ───────────────────────────────────────────────────────────
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 8
    final_k: int = 5          # chunks fed to LLM after reranking
    rerank_top_k: int = 8     # candidates retrieved before reranking

    # ── Storage ────────────────────────────────────────────────────────────────
    vector_db_path: str = "./faiss_db"
    upload_dir: str = "./uploads"

    # ── Upload limits ──────────────────────────────────────────────────────────
    max_file_size_mb: int = 50
    allowed_extensions: List[str] = [".pdf", ".txt", ".md", ".csv", ".docx"]

    # ── Debug ──────────────────────────────────────────────────────────────────
    debug: bool = False

    # ── CORS ───────────────────────────────────────────────────────────────────
    allowed_origins: str = "*"

    # ── Conversation ───────────────────────────────────────────────────────────
    max_history_turns: int = 6

    # ── Derived helpers ────────────────────────────────────────────────────────
    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def vector_db_path_resolved(self) -> str:
        p = Path(self.vector_db_path)
        p.mkdir(parents=True, exist_ok=True)
        return str(p.resolve())

    @property
    def faiss_index_path(self) -> str:
        """Alias for vector_db_path_resolved."""
        return self.vector_db_path_resolved

    @property
    def cors_origins(self) -> List[str]:
        if not self.allowed_origins or self.allowed_origins == "*":
            return ["*"]
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
