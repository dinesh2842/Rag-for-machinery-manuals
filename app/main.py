"""
app/main.py
───────────
FastAPI application factory.
Registers middleware, exception handlers, and routers.
"""
from __future__ import annotations

import time
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging


# ── Lifespan (startup / shutdown) ───────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up services on startup; clean up on shutdown."""
    settings = get_settings()
    os.makedirs("logs", exist_ok=True)
    setup_logging(level="INFO", json_logs=os.getenv("JSON_LOGS", "false") == "true")
    logger.info("🏍  Bajaj Manual RAG API starting up | v{}", settings.api_version)

    # Pre-warm the vector store connection (avoids cold-start on first request)
    from app.services.retrieval import get_vector_store
    try:
        get_vector_store()
        logger.info("✅ Vector store connected")
    except Exception as e:
        logger.warning("⚠️  Vector store not ready at startup: {}", e)

    yield  # Server runs here

    logger.info("Shutting down gracefully.")


# ── App Factory ──────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=(
            "Production RAG API for Bajaj motorcycle service manuals. "
            "Hybrid search (BM25 + semantic), cross-encoder re-ranking, "
            "and Gemini generation."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request Timing Middleware ──────────────────────────────────────────
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        response.headers["X-Process-Time-Ms"] = str(elapsed)
        logger.debug("{} {} → {} | {}ms", request.method, request.url.path,
                     response.status_code, elapsed)
        return response

    # ── Global Exception Handler ───────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled exception on {} {}: {}", request.method,
                     request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check logs for details."},
        )

    # ── Routers ───────────────────────────────────────────────────────────
    app.include_router(router)

    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    @app.get("/", include_in_schema=False)
    async def root():
        index_path = os.path.join("static", "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        return {
            "service": settings.api_title,
            "version": settings.api_version,
            "docs": "/docs",
        }

    # Mount the static directory for serving index.css and index.js
    app.mount("/static", StaticFiles(directory="static"), name="static")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,          # Hot-reload in development
        log_level="info",
    )
