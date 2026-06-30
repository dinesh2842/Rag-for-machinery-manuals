"""
app/services/rag_engine.py
──────────────────────────
The RAG orchestrator.  Connects every service in the right order:

  QueryRewriter → HybridRetriever (per query variant) → RRF fusion
  → Cross-encoder re-rank → Gemini LLM with structured prompt
  → Structured QueryResponse

This is the single entry point that the API router calls.
"""
from __future__ import annotations

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_not_exception_type
from app.core.exceptions import NetworkUnavailableError

from langchain.schema import Document
from loguru import logger

from app.core.config import get_settings
from app.models.schemas import (
    QueryRequest,
    QueryResponse,
    RetrievalStats,
    SourceChunk,
)
from app.services.gemini_client import generate_text
from app.services.query_rewriter import QueryRewriter
from app.services.retrieval import HybridRetriever, _reciprocal_rank_fusion


_SYSTEM_PROMPT = """You are an expert Bajaj motorcycle service technician and a precise \
technical manual assistant. Use ONLY the context below — which comes directly from \
official Bajaj service manuals — to answer the question.

Guidelines:
- Be exact: include torque values, part numbers, fluid grades, km intervals.
- Format maintenance schedules as a numbered list if the context contains one.
- If the context contains a table (marked [TABLE]...[/TABLE]), reproduce the relevant rows.
- If the answer is not in the context, say exactly: \
  "This information is not available in the indexed manuals."
- Never invent specifications. A wrong torque spec can damage an engine.
- End with the page reference(s) if available.

Context (from official Bajaj service manuals):
{context}
"""

class RAGEngine:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.rewriter = QueryRewriter()
        self.retriever = HybridRetriever()
        logger.info("RAGEngine initialised | llm={}", settings.llm_model)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=1, max=10),
        retry=retry_if_not_exception_type(NetworkUnavailableError)
    )
    def query(self, request: QueryRequest) -> QueryResponse:
        """
        Full RAG pipeline: rewrite → retrieve → rerank → generate → respond.
        """
        # Fail fast if DNS cannot resolve Gemini API host
        import socket
        try:
            socket.gethostbyname("generativeai.googleapis.com")
        except socket.gaierror as e:
            logger.error("Gemini API host is unreachable (DNS resolution failed).")
            raise NetworkUnavailableError(
                "Gemini API host (generativeai.googleapis.com) is unreachable. "
                "Please check your internet connection and DNS configuration."
            ) from e
        bike = request.bike_model.value
        section = request.section.value

        import concurrent.futures

        # ── Step 1: Parallel Query Rewriting & HyDE ────────────────────────
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_rewrite = executor.submit(self.rewriter.rewrite, request.question)
            future_hyde = executor.submit(self.rewriter.hyde, request.question)
            query_variants = future_rewrite.result()
            hyde_passage = future_hyde.result()

        all_queries = query_variants + [hyde_passage]
        rewritten_label = query_variants[1] if len(query_variants) > 1 else request.question

        # ── Step 2: Parallel Candidate Retrieval (Skip intermediate rerank) ─
        all_candidate_lists: list[list[Document]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_queries)) as executor:
            futures = [
                executor.submit(
                    self.retriever.retrieve,
                    query=q,
                    bike_model=bike,
                    section=section,
                    top_k=self.settings.retriever_k,
                    rerank=False,
                )
                for q in all_queries
            ]
            for future in futures:
                try:
                    docs_with_scores = future.result()
                    if docs_with_scores:
                        docs = [d for d, _ in docs_with_scores]
                        all_candidate_lists.append(docs)
                except Exception as e:
                    logger.error("Parallel candidate retrieval failed: {}", e)

        # ── Step 3: Final RRF fusion across all query variants ───────────────
        fused = _reciprocal_rank_fusion(all_candidate_lists)

        # ── Step 4: Final cross-encoder re-rank with the original question ───
        final_ranked = self.retriever._rerank(
            request.question,
            fused[:30],
            self.settings.final_top_k,
        )

        # ── Step 5: Build context string for LLM ────────────────────────────
        context_parts: list[str] = []
        source_chunks: list[SourceChunk] = []

        for rank, (doc, score) in enumerate(final_ranked):
            page = doc.metadata.get("page_number", "?")
            model_tag = doc.metadata.get("bike_model", bike)
            sec_tag = doc.metadata.get("section", section)

            context_parts.append(
                f"[Source {rank+1} | {model_tag.upper()} | {sec_tag} | Page {page}]\n"
                + doc.page_content
            )

            if request.include_sources:
                source_chunks.append(SourceChunk(
                    content=doc.page_content,
                    page_number=int(page) if str(page).isdigit() else 0,
                    bike_model=model_tag,
                    section=sec_tag,
                    relevance_score=round(float(score), 4),
                ))

        context = "\n\n---\n\n".join(context_parts)

        # ── Step 6: Generate answer ──────────────────────────────────────────
        if not context_parts:
            answer = "No relevant content found in the indexed manuals for this query."
        else:
            logger.info("Calling Gemini LLM | context_chunks={}", len(context_parts))
            prompt = (
                f"{_SYSTEM_PROMPT.format(context=context)}\n\n"
                f"Question: {request.question}"
            )
            answer = generate_text(
                prompt,
                model=self.settings.llm_model,
                temperature=self.settings.llm_temperature,
                max_output_tokens=self.settings.llm_max_tokens,
            )

        stats = RetrievalStats(
            bm25_candidates=self.settings.retriever_k,
            vector_candidates=self.settings.retriever_k,
            after_fusion=len(fused),
            after_reranking=len(final_ranked),
            llm_model=self.settings.llm_model,
            embedding_model=self.settings.embedding_model,
        )

        return QueryResponse(
            question=request.question,
            rewritten_query=rewritten_label,
            answer=answer,
            bike_model=bike,
            section=section,
            sources=source_chunks,
            retrieval_stats=stats,
        )
