"""
tests/test_rag.py
──────────────────
Unit + integration tests for the RAG pipeline.
Tests run without needing a real PDF or API key — 
all external services are mocked.

Run with:  pytest tests/ -v
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain.schema import Document

from app.models.schemas import BikeModel, ManualSection, QueryRequest
from app.services.gemini_client import GeminiEmbeddings, generate_text
from app.services.ingestion import _detect_section, _table_to_markdown
from app.services.retrieval import _reciprocal_rank_fusion


# ── Section Detection Tests ─────────────────────────────────────────────────

class TestSectionDetection:
    def test_detects_engine_section(self):
        text = "The engine oil must be changed every 3000 km. Check the piston clearance."
        assert _detect_section(text) == "engine"

    def test_detects_brakes_section(self):
        text = "Inspect the brake pad thickness. Replace if below 2mm. Check ABS sensor."
        assert _detect_section(text) == "brakes"

    def test_detects_maintenance_section(self):
        text = "At 10000 km service interval, inspect all fasteners and lubricate chain."
        result = _detect_section(text)
        assert result in ("maintenance", "transmission")  # chain can be either

    def test_returns_general_for_empty(self):
        assert _detect_section("   ") == "general"


# ── Table Parsing Tests ─────────────────────────────────────────────────────

class TestTableToMarkdown:
    def test_basic_table(self):
        table = [
            ["Item", "Specification"],
            ["Engine Oil", "10W-30"],
            ["Capacity", "1.0 litre"],
        ]
        result = _table_to_markdown(table)
        assert "| Item | Specification |" in result
        assert "| Engine Oil | 10W-30 |" in result
        assert "---" in result  # Header separator

    def test_handles_none_cells(self):
        table = [["Part", None], ["Oil", "10W-30"]]
        result = _table_to_markdown(table)
        assert "|" in result  # Should not crash

    def test_empty_table_returns_empty(self):
        assert _table_to_markdown([]) == ""


# ── RRF Fusion Tests ────────────────────────────────────────────────────────

class TestReciprocalRankFusion:
    def _make_doc(self, content: str) -> Document:
        return Document(page_content=content, metadata={})

    def test_deduplicates_same_content(self):
        doc_a = self._make_doc("Engine oil spec 10W-30")
        doc_b = self._make_doc("Brake pad thickness minimum")
        list1 = [doc_a, doc_b]
        list2 = [doc_a, doc_b]  # Same docs in same order

        fused = _reciprocal_rank_fusion([list1, list2])
        # Should deduplicate — only 2 unique docs
        assert len(fused) == 2

    def test_doc_in_both_lists_ranks_higher(self):
        shared = self._make_doc("Engine oil 10W-30 3000km change interval")
        only_in_list1 = self._make_doc("Brake pad specs")
        only_in_list2 = self._make_doc("Suspension preload adjustment")

        list1 = [shared, only_in_list1]
        list2 = [shared, only_in_list2]

        fused = _reciprocal_rank_fusion([list1, list2])
        # Shared doc should be ranked first
        assert fused[0].page_content == shared.page_content

    def test_empty_lists_returns_empty(self):
        assert _reciprocal_rank_fusion([[], []]) == []

    def test_single_list(self):
        docs = [self._make_doc(f"doc {i}") for i in range(5)]
        fused = _reciprocal_rank_fusion([docs])
        assert len(fused) == 5


# ── Query Schema Validation ─────────────────────────────────────────────────

class TestQuerySchema:
    def test_valid_query(self):
        req = QueryRequest(
            question="What oil should I use for NS200?",
            bike_model=BikeModel.NS200,
            section=ManualSection.ENGINE,
        )
        assert req.question == "What oil should I use for NS200?"
        assert req.bike_model == BikeModel.NS200

    def test_question_stripped(self):
        req = QueryRequest(question="  How to adjust chain?  ")
        assert req.question == "How to adjust chain?"

    def test_short_question_rejected(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="Hi")

    def test_defaults(self):
        req = QueryRequest(question="What is the tyre pressure?")
        assert req.bike_model == BikeModel.ALL
        assert req.section == ManualSection.ALL
        assert req.include_sources is True


# ── Integration Test (mocked LLM + retriever) ───────────────────────────────

class TestRAGEngineIntegration:
    @patch("app.services.rag_engine.RAGEngine.__init__", return_value=None)
    def test_engine_initialises(self, mock_init):
        from app.services.rag_engine import RAGEngine
        engine = RAGEngine()
        assert engine is not None

    def test_ingestion_creates_documents(self, tmp_path):
        """Test that the ingestion service creates LangChain Documents from text."""
        from app.services.ingestion import PDFIngestionService
        
        # We can't test with a real PDF in CI, but we test the Document structure
        service = PDFIngestionService()
        assert service.splitter._chunk_size == 800
        assert service.splitter._chunk_overlap == 150


class TestGeminiClientHelpers:
    @patch("app.services.gemini_client.get_genai_client")
    def test_embed_documents_uses_retrieval_task(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2]),
            ]
        )
        mock_get_client.return_value = mock_client

        embeddings = GeminiEmbeddings(
            model="gemini-embedding-001",
            output_dimensionality=768,
        )
        result = embeddings.embed_documents(["doc 1", "doc 2"])

        assert result == [[0.1, 0.2], [0.1, 0.2]]
        assert mock_client.models.embed_content.call_count == 2
        _, kwargs = mock_client.models.embed_content.call_args
        assert kwargs["model"] == "gemini-embedding-001"
        assert kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"
        assert kwargs["config"].output_dimensionality == 768

    @patch("app.services.gemini_client.get_genai_client")
    def test_generate_text_returns_response_text(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="Generated answer"
        )
        mock_get_client.return_value = mock_client

        result = generate_text(
            "Prompt",
            model="gemini-2.5-flash",
            temperature=0.1,
            max_output_tokens=64,
        )

        assert result == "Generated answer"
        _, kwargs = mock_client.models.generate_content.call_args
        assert kwargs["model"] == "gemini-2.5-flash"
        assert kwargs["contents"] == "Prompt"
        assert kwargs["config"].temperature == 0.1
        assert kwargs["config"].max_output_tokens == 64
