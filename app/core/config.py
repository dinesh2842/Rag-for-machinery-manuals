"""
app/core/config.py
──────────────────
Central configuration loaded from environment variables / .env file.
Pydantic-settings validates types at startup — bad config fails fast.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Google / Gemini ─────────────────────────────────────────────────────
    google_api_key: str = ""

    # Gemini models
    llm_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768

    # ── Vector Store ────────────────────────────────────────────────────────
    chroma_db_dir: str = "./data/chroma_db"
    collection_name: str = "bajaj_manuals"

    # ── Retrieval Tuning ────────────────────────────────────────────────────
    # Hybrid search weights (must sum to 1.0)
    bm25_weight: float = 0.35          # Keyword match — great for part numbers
    vector_weight: float = 0.65        # Semantic match — great for intent

    # How many candidates each retriever fetches before fusion + re-ranking
    retriever_k: int = 20
    # Final chunks passed to the LLM after re-ranking
    final_top_k: int = 5

    # Cross-encoder model (runs locally, no extra API cost)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = 800
    chunk_overlap: int = 150

    # ── API ──────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_title: str = "Bajaj Bike Manual RAG API"
    api_version: str = "1.0.0"
    cors_origins: list[str] = ["*"]

    # ── LLM Generation ───────────────────────────────────────────────────────
    llm_temperature: float = 0.1       # Low temp → factual, deterministic answers
    llm_max_tokens: int = 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
