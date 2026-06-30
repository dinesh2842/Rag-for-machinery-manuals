"""
app/services/gemini_client.py
─────────────────────────────
Shared Google GenAI client helpers for embeddings and text generation.
This replaces the deprecated google-generativeai / langchain-google-genai path.
"""
from __future__ import annotations

import concurrent.futures
from functools import lru_cache
import traceback

from google import genai
from google.genai import types
from langchain_core.embeddings import Embeddings
from loguru import logger

from app.core.config import get_settings


@lru_cache(maxsize=1)
def get_genai_client() -> genai.Client:
    """Return a cached Google GenAI client."""
    settings = get_settings()
    if not settings.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Set it in your environment or .env file."
        )
    return genai.Client(
        api_key=settings.google_api_key,
        http_options=types.HttpOptions(timeout=120_000)
    )


class GeminiEmbeddings(Embeddings):
    """LangChain-compatible embeddings adapter backed by google.genai."""

    def __init__(self, model: str, output_dimensionality: int | None = None) -> None:
        self.model = model
        self.output_dimensionality = output_dimensionality

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []

        config_kwargs: dict[str, object] = {}
        # task_type is deprecated and raises a ClientError / 400 Bad Request on gemini-embedding-2
        if "gemini-embedding-2" not in self.model:
            config_kwargs["task_type"] = task_type

        if self.output_dimensionality is not None:
            config_kwargs["output_dimensionality"] = self.output_dimensionality

        # Use native batch embedding (limited to 250 items per request by Gemini API)
        chunk_size = 250
        all_embeddings: list[list[float]] = []
        
        try:
            client = get_genai_client()
            for i in range(0, len(texts), chunk_size):
                chunk = texts[i : i + chunk_size]
                response = client.models.embed_content(
                    model=self.model,
                    contents=chunk,
                    config=types.EmbedContentConfig(**config_kwargs),
                )
                if response.embeddings:
                    for emb in response.embeddings:
                        all_embeddings.append(emb.values)
                else:
                    all_embeddings.extend([[] for _ in chunk])
            return all_embeddings
        except Exception as e:
            logger.error("Embedding generation failed for model {}: {}", self.model, e)
            logger.error(traceback.format_exc())
            from app.core.exceptions import NetworkUnavailableError
            err_msg = str(e)
            if "name resolution" in err_msg or "ConnectError" in err_msg or "gaierror" in err_msg or "ConnectFailed" in err_msg:
                raise NetworkUnavailableError(
                    "Gemini API is unreachable. Please check your internet connection and DNS settings."
                ) from e
            raise e

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        embeddings = self._embed([text], task_type="RETRIEVAL_QUERY")
        return embeddings[0] if embeddings else []


def generate_text(
    prompt: str,
    *,
    model: str,
    temperature: float,
    max_output_tokens: int | None = None,
) -> str:
    """Generate a plain-text response using the Google GenAI SDK."""
    config_kwargs: dict[str, object] = {"temperature": temperature}
    if max_output_tokens is not None:
        config_kwargs["max_output_tokens"] = max_output_tokens

    try:
        response = get_genai_client().models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return (response.text or "").strip()
    except Exception as e:
        logger.error("generate_text failed for model {}: {}", model, e)
        logger.error(traceback.format_exc())
        from app.core.exceptions import NetworkUnavailableError
        err_msg = str(e)
        if "name resolution" in err_msg or "ConnectError" in err_msg or "gaierror" in err_msg or "ConnectFailed" in err_msg:
            raise NetworkUnavailableError(
                "Gemini API is unreachable. Please check your internet connection and DNS settings."
            ) from e
        raise e
