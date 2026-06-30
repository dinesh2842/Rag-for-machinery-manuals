"""
app/services/ingestion.py
─────────────────────────
Production PDF ingestion pipeline:
  1. Extract text + tables with pdfplumber (better than PyPDF for specs)
  2. Detect manual sections via keyword heuristics → stored as metadata
  3. Chunk with RecursiveCharacterTextSplitter
  4. Embed + upsert into Chroma with rich metadata

Why pdfplumber over PyPDFLoader?
  - Extracts tables as structured text (torque specs, service intervals)
  - Preserves column alignment in spec sheets
  - Gives bounding-box info so we know page number reliably
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pdfplumber
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from app.core.config import get_settings


# ── Section Detection ──────────────────────────────────────────────────────

_SECTION_KEYWORDS: dict[str, list[str]] = {
    "engine": [
        "engine", "cylinder", "piston", "crankshaft", "camshaft",
        "valve", "compression", "torque", "horsepower", "rpm",
        "oil change", "engine oil", "coolant",
    ],
    "brakes": [
        "brake", "abs", "disc", "caliper", "pad", "rotor",
        "master cylinder", "brake fluid", "braking",
    ],
    "suspension": [
        "suspension", "fork", "shock absorber", "spring", "damper",
        "preload", "rebound", "front fork", "rear shock",
    ],
    "electrical": [
        "battery", "fuse", "wiring", "ignition", "spark plug",
        "alternator", "regulator", "relay", "ecu", "sensor",
        "headlight", "indicator", "horn",
    ],
    "maintenance": [
        "service", "maintenance", "schedule", "inspect", "replace",
        "lubricate", "clean", "adjust", "tighten", "torque spec",
        "km", "kilometers", "interval",
    ],
    "transmission": [
        "gear", "clutch", "gearbox", "shift", "transmission",
        "chain", "sprocket", "drive",
    ],
    "fuel_system": [
        "fuel", "carburetor", "injector", "throttle", "air filter",
        "fuel pump", "petrol", "tank", "choke",
    ],
    "body_frame": [
        "frame", "body", "fairing", "panel", "seat", "handlebar",
        "footpeg", "exhaust", "muffler", "mirror",
    ],
}


def _detect_section(text: str) -> str:
    """Return the most likely manual section based on keyword frequency."""
    lower = text.lower()
    scores: dict[str, int] = {}
    for section, keywords in _SECTION_KEYWORDS.items():
        scores[section] = sum(lower.count(kw) for kw in keywords)
    best = max(scores, key=lambda s: scores[s])
    return best if scores[best] > 0 else "general"


def _extract_service_intervals(text: str) -> list[str]:
    """Pull out maintenance interval lines like '3000 km — Change engine oil'."""
    pattern = re.compile(
        r"(\d[\d,]*\s*(?:km|kilometers|miles|hours?).*?)(?:\n|$)",
        re.IGNORECASE,
    )
    return [m.group(0).strip() for m in pattern.finditer(text)]


def _table_to_markdown(table: list[list[Optional[str]]]) -> str:
    """Convert pdfplumber table to markdown so LLM can read structured specs."""
    if not table:
        return ""
    rows = []
    for i, row in enumerate(table):
        cleaned = [str(cell or "").strip().replace("\n", " ") for cell in row]
        rows.append("| " + " | ".join(cleaned) + " |")
        if i == 0:  # Header separator
            rows.append("|" + "|".join(["---"] * len(row)) + "|")
    return "\n".join(rows)


# ── Core Ingestion ──────────────────────────────────────────────────────────

class PDFIngestionService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def ingest(
        self,
        pdf_path: Path,
        bike_model: str,
        section_override: str = "all",
    ) -> list[Document]:
        """
        Full ingestion pipeline.
        Returns a list of LangChain Documents ready for embedding.
        """
        logger.info("Ingesting PDF | file={} | bike={}", pdf_path.name, bike_model)
        raw_docs = self._extract_from_pdf(pdf_path, bike_model)
        chunks = self.splitter.split_documents(raw_docs)

        # Enrich metadata post-split
        for chunk in chunks:
            chunk.metadata["section"] = (
                section_override
                if section_override != "all"
                else _detect_section(chunk.page_content)
            )
            chunk.metadata["bike_model"] = bike_model
            chunk.metadata["source_file"] = pdf_path.name
            chunk.metadata["char_count"] = len(chunk.page_content)

            # Tag chunks that contain service intervals — useful for maintenance queries
            intervals = _extract_service_intervals(chunk.page_content)
            chunk.metadata["has_service_interval"] = len(intervals) > 0
            if intervals:
                chunk.metadata["service_intervals"] = " | ".join(intervals[:3])

        logger.info(
            "Ingestion complete | pages={} | chunks={}",
            len(raw_docs), len(chunks)
        )
        return chunks

    def _extract_from_pdf(self, pdf_path: Path, bike_model: str) -> list[Document]:
        """Use pdfplumber to extract text AND tables from every page."""
        docs: list[Document] = []

        with pdfplumber.open(str(pdf_path)) as pdf:
            total_pages = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                table_text = ""

                # Extract tables → markdown (catches torque specs, service charts)
                tables = page.extract_tables()
                if tables:
                    table_parts = [_table_to_markdown(t) for t in tables if t]
                    table_text = "\n\n[TABLE]\n" + "\n\n".join(table_parts) + "\n[/TABLE]"

                combined = (page_text + table_text).strip()
                if not combined:
                    continue   # Skip blank pages

                docs.append(Document(
                    page_content=combined,
                    metadata={
                        "page_number": page_num,
                        "total_pages": total_pages,
                        "bike_model": bike_model,
                        "source_file": pdf_path.name,
                    },
                ))

        return docs
