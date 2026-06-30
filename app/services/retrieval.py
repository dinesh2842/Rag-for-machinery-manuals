"""
app/services/retrieval.py
─────────────────────────
Hybrid retriever: BM25 (keyword) + Chroma (semantic) fused with
Reciprocal Rank Fusion (RRF), then re-ranked by a cross-encoder.

Why this beats plain vector search for bike manuals:
─────────────────────────────────────────────────────
  • Part numbers ("17213-KYJ-900") and torque values ("12 Nm") are exact
    strings — semantic embeddings miss them; BM25 nails them.
  • User questions like "what should I check at 10000 km?" need semantic
    understanding — BM25 can't do that; vectors can.
  • RRF combines both rank lists fairly, without needing score calibration.
  • Cross-encoder re-ranking compares the FULL question against each chunk —
    much more accurate than cosine similarity on embeddings alone.
"""
from __future__ import annotations

from typing import Optional

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import chromadb.config
from langchain.schema import Document
from langchain_chroma import Chroma
from loguru import logger
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.services.gemini_client import GeminiEmbeddings


# ── Reciprocal Rank Fusion ──────────────────────────────────────────────────

def _reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k: int = 60,
) -> list[Document]:
    """
    Merge multiple ranked lists into one using RRF.
    k=60 is the standard constant from the original RRF paper.
    Higher k reduces the impact of top positions — keeps things balanced.
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            # Use content hash as unique key (page_content is our ground truth)
            doc_id = hash(doc.page_content)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            doc_map[doc_id] = doc

    sorted_ids = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [doc_map[i] for i in sorted_ids]


# ── Vector Store Singleton ──────────────────────────────────────────────────

_vector_store: Optional[Chroma] = None


def get_vector_store() -> Chroma:
    global _vector_store
    if _vector_store is None:
        settings = get_settings()
        embeddings = GeminiEmbeddings(
            model=settings.embedding_model,
        )
        _vector_store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=embeddings,
            persist_directory=settings.chroma_db_dir,
        )
        logger.info("Vector store connected | dir={}", settings.chroma_db_dir)
    return _vector_store


# ── Global BM25 Cache ──────────────────────────────────────────────────────
# Key: (bike_model, section)
# Value: (bm25_instance, list of Documents)
_BM25_CACHE: dict[tuple[str, str], tuple[BM25Okapi, list[Document]]] = {}


def index_documents(chunks: list[Document], batch_size: int = 100) -> int:
    """Add document chunks to the vector store in batches. Returns number indexed."""
    store = get_vector_store()
    
    # Filter out empty chunks to prevent langchain-chroma indexing bugs
    valid_chunks = [c for c in chunks if c.page_content.strip()]
    
    # Insert in batches to avoid Gemini embedding API limits (max 100 docs/request)
    for i in range(0, len(valid_chunks), batch_size):
        store.add_documents(valid_chunks[i : i + batch_size])
        
    logger.info("Indexed {} chunks into vector store", len(valid_chunks))
    
    # Invalidate cache
    global _BM25_CACHE
    _BM25_CACHE.clear()
    logger.info("BM25 cache cleared due to indexing of new documents.")
    
    return len(valid_chunks)


# ── Hybrid Retriever ────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Combines BM25 and Chroma vector retrieval using Reciprocal Rank Fusion,
    then re-ranks with a cross-encoder for maximum relevance.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._cross_encoder = CrossEncoder(self.settings.reranker_model)
        logger.info("HybridRetriever ready | reranker={}", self.settings.reranker_model)

    def retrieve(
        self,
        query: str,
        bike_model: str = "all",
        section: str = "all",
        top_k: Optional[int] = None,
        rerank: bool = True,
    ) -> list[tuple[Document, float]]:
        """
        Full retrieval pipeline.
        Returns list of (Document, relevance_score) sorted best-first.
        """
        k = self.settings.retriever_k
        final_k = top_k or self.settings.final_top_k

        # ── 1. Vector search ─────────────────────────────────────────────
        vector_docs = self._vector_search(query, k, bike_model, section)
        logger.debug("Vector search returned {} docs", len(vector_docs))

        # ── 2. BM25 keyword search ────────────────────────────────────────
        bm25_docs = self._bm25_search(query, k, bike_model, section)
        logger.debug("BM25 search returned {} docs", len(bm25_docs))

        # ── 3. Reciprocal Rank Fusion ─────────────────────────────────────
        fused = _reciprocal_rank_fusion([vector_docs, bm25_docs])
        logger.debug("After RRF fusion: {} unique docs", len(fused))

        if not fused:
            return []

        # ── 4. Cross-encoder re-ranking ───────────────────────────────────
        if rerank:
            ranked = self._rerank(query, fused[:30], final_k)  # Re-rank top-30 max
        else:
            # Skip cross-encoder and return top-k fused results
            ranked = [(doc, 1.0) for doc in fused[:k]]
            
        logger.info(
            "Retrieval complete | bm25={} vector={} fused={} final={}",
            len(bm25_docs), len(vector_docs), len(fused), len(ranked)
        )
        return ranked

    # ── Internal Methods ────────────────────────────────────────────────────

    def _build_filter(self, bike_model: str, section: str) -> Optional[dict]:
        """Build Chroma metadata filter dict."""
        conditions = []
        if bike_model != "all":
            conditions.append({"bike_model": {"$eq": bike_model}})
        if section != "all":
            conditions.append({"section": {"$eq": section}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _vector_search(
        self, query: str, k: int, bike_model: str, section: str
    ) -> list[Document]:
        store = get_vector_store()
        where = self._build_filter(bike_model, section)
        try:
            results = store.similarity_search(query, k=k, filter=where)
            return results
        except Exception as e:
            logger.warning("Vector search error: {}", e)
            return []

    def _bm25_search(
        self, query: str, k: int, bike_model: str, section: str
    ) -> list[Document]:
        """
        BM25 over the persisted Chroma collection.
        Uses in-memory cache _BM25_CACHE to avoid rebuilding the BM25 index on every variant.
        """
        import os
        cache_key = (bike_model, section)
        global _BM25_CACHE
        
        if cache_key in _BM25_CACHE:
            bm25, candidate_docs = _BM25_CACHE[cache_key]
            logger.debug("BM25 cache hit for key: {}", cache_key)
        else:
            logger.info("BM25 cache miss for key: {}. Building BM25 index...", cache_key)
            store = get_vector_store()
            where = self._build_filter(bike_model, section)
            
            abs_db_path = os.path.abspath(self.settings.chroma_db_dir)
            count = store._collection.count()
            logger.debug("BM25 details | cwd={} | db_path={} | collection_count={} | filter={}",
                         os.getcwd(), abs_db_path, count, where)

            try:
                # Fetch all candidate docs directly from the Chroma collection
                if where:
                    results = store._collection.get(where=where, include=["documents", "metadatas"])
                else:
                    results = store._collection.get(include=["documents", "metadatas"])
                
                doc_len = len(results.get("documents", [])) if results else 0
                logger.debug("BM25 fetched documents count: {}", doc_len)
            except Exception as e:
                logger.warning("BM25 document fetch failed: {}", e)
                return []

            if not results or not results.get("documents"):
                return []

            # Tokenise for BM25
            corpus = [doc.lower().split() for doc in results["documents"]]
            bm25 = BM25Okapi(corpus)
            candidate_docs = [
                Document(
                    page_content=results["documents"][i],
                    metadata=results["metadatas"][i] if results.get("metadatas") else {},
                )
                for i in range(len(results["documents"]))
            ]
            _BM25_CACHE[cache_key] = (bm25, candidate_docs)

        query_tokens = query.lower().split()
        scores = bm25.get_scores(query_tokens)

        # Return top-k by BM25 score
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            candidate_docs[i]
            for i in top_indices if scores[i] > 0
        ]

    def _rerank(
        self, query: str, docs: list[Document], top_k: int
    ) -> list[tuple[Document, float]]:
        """
        Score each chunk against the full query using a cross-encoder.
        Cross-encoders are slower but FAR more accurate than cosine similarity
        because they attend to both texts jointly.
        """
        pairs = [[query, doc.page_content] for doc in docs]
        scores = self._cross_encoder.predict(pairs)  # numpy array of floats

        doc_scores = sorted(
            zip(docs, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return doc_scores[:top_k]
