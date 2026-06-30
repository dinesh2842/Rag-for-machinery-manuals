"""
app/api/routes.py
─────────────────
FastAPI route definitions.

Endpoints:
  POST /api/v1/ingest    — Upload a PDF manual and index it
  POST /api/v1/query     — Ask a question, get a structured answer
  GET  /api/v1/health    — Vector store status and indexed doc count
  GET  /api/v1/models    — List available bike models in the index
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from loguru import logger

from app.core.config import Settings, get_settings
from app.models.schemas import (
    BikeModel,
    HealthResponse,
    IngestResponse,
    ManualSection,
    QueryRequest,
    QueryResponse,
)
from app.services.ingestion import PDFIngestionService
from app.services.rag_engine import RAGEngine
from app.services.retrieval import get_vector_store, index_documents

router = APIRouter(prefix="/api/v1", tags=["RAG"])

# Lazily initialised singletons (avoids cold-start loading all models on import)
_rag_engine: RAGEngine | None = None
_ingestion_service: PDFIngestionService | None = None


def _get_rag_engine() -> RAGEngine:
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine()
    return _rag_engine


def _get_ingestion() -> PDFIngestionService:
    global _ingestion_service
    if _ingestion_service is None:
        _ingestion_service = PDFIngestionService()
    return _ingestion_service


# ── Health ──────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, summary="System health check")
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Check that the vector store is reachable and return indexed doc count."""
    try:
        store = get_vector_store()
        collection = store._collection
        count = collection.count()

        # Get unique bike models from metadata
        try:
            results = collection.get(include=["metadatas"])
            models = {
                m.get("bike_model", "unknown")
                for m in (results.get("metadatas") or [])
            }
            indexed_manuals = len(models)
        except Exception:
            indexed_manuals = 0

        return HealthResponse(
            status="healthy",
            vector_store="connected",
            indexed_manuals=indexed_manuals,
            total_chunks=count,
            models={
                "llm": settings.llm_model,
                "embedding": settings.embedding_model,
                "reranker": settings.reranker_model,
            },
        )
    except Exception as e:
        logger.error("Health check failed: {}", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {str(e)}",
        )


# ── Ingest ──────────────────────────────────────────────────────────────────

@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a Bajaj service manual PDF",
)
async def ingest_manual(
    file: UploadFile = File(..., description="PDF service manual"),
    bike_model: BikeModel = Form(..., description="Which bike this manual is for"),
    section: ManualSection = Form(ManualSection.ALL),
    ingestion: PDFIngestionService = Depends(_get_ingestion),
) -> IngestResponse:
    """
    Upload a PDF and index it into the vector store.
    Files are streamed to a temp directory — nothing is stored on disk permanently.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only PDF files are accepted.",
        )

    logger.info("Ingest request | file={} | bike={}", file.filename, bike_model.value)

    # Write upload to temp file (pdfplumber needs a real file path)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        chunks = ingestion.ingest(tmp_path, bike_model.value, section.value)
        num_indexed = index_documents(chunks)
        pages = len({c.metadata.get("page_number") for c in chunks})

        logger.info(
            "Ingest success | file={} | chunks={} | pages={}",
            file.filename, num_indexed, pages,
        )

        return IngestResponse(
            status="success",
            bike_model=bike_model.value,
            filename=file.filename,
            chunks_indexed=num_indexed,
            pages_processed=pages,
            message=f"Successfully indexed {num_indexed} chunks from {pages} pages.",
        )
    except Exception as e:
        logger.error("Ingest failed | file={} | error={}", file.filename, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        )
    finally:
        tmp_path.unlink(missing_ok=True)   # Always clean up temp file


# ── Query ───────────────────────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question about a Bajaj service manual",
)
async def query_manual(
    request: QueryRequest,
    engine: RAGEngine = Depends(_get_rag_engine),
) -> QueryResponse:
    """
    Full RAG pipeline:
    1. Query rewriting (3 variants + HyDE)
    2. Hybrid search (BM25 + vector) per variant
    3. Reciprocal Rank Fusion
    4. Cross-encoder re-ranking
    5. Gemini 2.0 Flash answer generation
    """
    logger.info(
        "Query | bike={} section={} question='{}'",
        request.bike_model.value, request.section.value, request.question,
    )
    try:
        response = engine.query(request)
        return response
    except Exception as e:
        logger.error("Query failed: {}", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}",
        )


# ── List Models ──────────────────────────────────────────────────────────────

@router.get(
    "/models",
    summary="List bike models indexed in the vector store",
)
async def list_models() -> JSONResponse:
    """Returns all unique bike models currently indexed."""
    try:
        store = get_vector_store()
        results = store._collection.get(include=["metadatas"])
        models = sorted({
            m.get("bike_model", "unknown")
            for m in (results.get("metadatas") or [])
        })
        return JSONResponse({"indexed_models": models, "count": len(models)})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
