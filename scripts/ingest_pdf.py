"""
scripts/ingest_pdf.py
─────────────────────
CLI script to ingest a PDF directly (without the API).
Useful for batch loading all manuals before deploying the API.

Usage:
  python scripts/ingest_pdf.py --pdf path/to/manual.pdf --bike ns200
  python scripts/ingest_pdf.py --pdf path/to/manual.pdf --bike dominar400 --section engine
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make sure we can import from app/
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from app.services.ingestion import PDFIngestionService
from app.services.retrieval import index_documents
from loguru import logger


VALID_BIKES = ["ns200", "ns160", "dominar400", "pulsar150", "avenger", "all"]
VALID_SECTIONS = [
    "engine", "brakes", "suspension", "electrical",
    "maintenance", "transmission", "fuel_system", "body_frame", "all"
]


def main():
    parser = argparse.ArgumentParser(description="Ingest a Bajaj service manual PDF")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument(
        "--bike",
        required=True,
        choices=VALID_BIKES,
        help="Bike model this manual covers",
    )
    parser.add_argument(
        "--section",
        default="all",
        choices=VALID_SECTIONS,
        help="Manual section override (default: auto-detect)",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        logger.error("File not found: {}", pdf_path)
        sys.exit(1)

    logger.info("Starting ingestion | pdf={} | bike={} | section={}", 
                pdf_path.name, args.bike, args.section)

    service = PDFIngestionService()
    chunks = service.ingest(pdf_path, args.bike, args.section)
    num_indexed = index_documents(chunks)

    logger.success(
        "✅ Done! Indexed {} chunks from {} | Chroma DB updated.",
        num_indexed, pdf_path.name
    )


if __name__ == "__main__":
    main()
