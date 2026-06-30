"""
app/models/schemas.py
─────────────────────
All Pydantic request / response models.
Strict types mean bad payloads are rejected before they touch business logic.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ── Enums ──────────────────────────────────────────────────────────────────

class BikeModel(str, Enum):
    NS200     = "ns200"
    NS160     = "ns160"
    DOMINAR400 = "dominar400"
    PULSAR150  = "pulsar150"
    AVENGER    = "avenger"
    ALL        = "all"           # Search across all manuals


class ManualSection(str, Enum):
    ENGINE        = "engine"
    BRAKES        = "brakes"
    SUSPENSION    = "suspension"
    ELECTRICAL    = "electrical"
    MAINTENANCE   = "maintenance"
    TRANSMISSION  = "transmission"
    FUEL_SYSTEM   = "fuel_system"
    BODY_FRAME    = "body_frame"
    ALL           = "all"


# ── Ingest ─────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    bike_model: BikeModel = Field(..., description="Which bike this manual belongs to")
    section: ManualSection = Field(
        ManualSection.ALL,
        description="Manual section (used as metadata for filtered retrieval)"
    )

    @field_validator("bike_model", mode="before")
    @classmethod
    def lower_bike(cls, v: str) -> str:
        return v.lower()


class IngestResponse(BaseModel):
    status: str
    bike_model: str
    filename: str
    chunks_indexed: int
    pages_processed: int
    message: str


# ── Source Chunk (returned in every answer) ──────────────────────────────

class SourceChunk(BaseModel):
    content: str = Field(..., description="The exact text chunk used")
    page_number: int = Field(..., description="PDF page number (1-indexed)")
    bike_model: str
    section: str
    relevance_score: float = Field(..., description="Cross-encoder score 0-1")


# ── Query ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="User's natural language question about the bike"
    )
    bike_model: BikeModel = Field(
        BikeModel.ALL,
        description="Filter results to a specific bike model"
    )
    section: ManualSection = Field(
        ManualSection.ALL,
        description="Filter results to a specific manual section"
    )
    include_sources: bool = Field(
        True,
        description="Whether to include source chunks in the response"
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        return v.strip()


class QueryResponse(BaseModel):
    question: str
    rewritten_query: str = Field(..., description="Query after expansion for better retrieval")
    answer: str
    bike_model: str
    section: str
    sources: list[SourceChunk] = Field(default_factory=list)
    retrieval_stats: RetrievalStats


class RetrievalStats(BaseModel):
    bm25_candidates: int
    vector_candidates: int
    after_fusion: int
    after_reranking: int
    llm_model: str
    embedding_model: str


# ── Health ─────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    vector_store: str
    indexed_manuals: int
    total_chunks: int
    models: dict[str, str]
