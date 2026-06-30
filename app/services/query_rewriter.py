"""
app/services/query_rewriter.py
──────────────────────────────
Query expansion using two complementary techniques:

1. Multi-Query Rewriting
   Generates 3 variants of the user's question to cover different phrasings.
   "oil for ns200" → also searches "engine lubricant specification NS200 ABS"

2. HyDE (Hypothetical Document Embeddings) — optional, for hard queries
   Generates a fake ideal answer, then embeds THAT instead of the question.
   Bike manuals are technical, so HyDE works very well here because the
   fake answer uses the same jargon as the real manual chunks.

Only the expanded queries are returned; the LLM does NOT see them.
The retrieval service runs all variants, then fuses results.
"""
from __future__ import annotations

from tenacity import retry, stop_after_attempt, wait_exponential

from loguru import logger

from app.core.config import get_settings
from app.services.gemini_client import generate_text


_REWRITE_SYSTEM_PROMPT = """You are an expert in Bajaj motorcycle service manuals.
Your task is to rewrite a user's question into 3 alternative search queries
that will retrieve the most relevant chunks from a technical service manual.

Rules:
- Include technical terms (e.g. "engine oil" not just "oil")
- Include likely part names, spec types, or km intervals if relevant
- Each query on a new line, no numbering or bullets
- Keep each query under 15 words
- Think about what a mechanic or service manual would say"""

_REWRITE_USER_PROMPT = "Original question: {question}\n\nGenerate 3 alternative queries:"

_HYDE_SYSTEM_PROMPT = """You are a Bajaj motorcycle service manual.
Write a precise, technical 2-sentence passage that directly answers the question,
exactly as it would appear in an official Bajaj service manual.
Use specific numbers, units, and technical terminology.
Do not say you don't know — always write a plausible manual excerpt."""

_HYDE_USER_PROMPT = "Question: {question}"


class QueryRewriter:
    def __init__(self) -> None:
        settings = get_settings()
        self._model = settings.llm_model
        self._temperature = 0.3
        self._max_output_tokens = 256

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def rewrite(self, question: str) -> list[str]:
        """
        Returns [original_question, variant1, variant2, variant3].
        All 4 are used for retrieval; best chunks surface after RRF fusion.
        """
        try:
            prompt = (
                f"{_REWRITE_SYSTEM_PROMPT}\n\n"
                f"{_REWRITE_USER_PROMPT.format(question=question)}"
            )
            raw = generate_text(
                prompt,
                model=self._model,
                temperature=self._temperature,
                max_output_tokens=self._max_output_tokens,
            )
            variants = [line.strip() for line in raw.strip().splitlines() if line.strip()]
            queries = [question] + variants[:3]
            logger.info("Query rewrite | original='{}' variants={}", question, variants[:3])
            return queries
        except Exception as e:
            logger.warning("Query rewrite failed, using original: {}", e)
            return [question]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def hyde(self, question: str) -> str:
        """
        Generate a hypothetical answer to use as an additional retrieval query.
        Returns the hypothetical passage as a string.
        """
        try:
            prompt = (
                f"{_HYDE_SYSTEM_PROMPT}\n\n"
                f"{_HYDE_USER_PROMPT.format(question=question)}"
            )
            result = generate_text(
                prompt,
                model=self._model,
                temperature=self._temperature,
                max_output_tokens=self._max_output_tokens,
            )
            logger.debug("HyDE passage generated | len={}", len(result))
            return result
        except Exception as e:
            logger.warning("HyDE failed, skipping: {}", e)
            return question
