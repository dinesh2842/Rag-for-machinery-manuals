"""
scripts/query_cli.py
────────────────────
Interactive CLI to test the full RAG pipeline without spinning up FastAPI.
Great for development, debugging, and demo-ing in an interview.

Usage:
  python scripts/query_cli.py
  python scripts/query_cli.py --bike ns200 --section maintenance
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from app.models.schemas import BikeModel, ManualSection, QueryRequest
from app.services.rag_engine import RAGEngine

console = Console()


def render_response(response) -> None:
    """Pretty-print the RAG response using rich."""
    console.print()

    # Main answer panel
    console.print(Panel(
        Text(response.answer),
        title=f"[bold green]Answer[/bold green]",
        subtitle=f"[dim]Rewritten query: {response.rewritten_query}[/dim]",
        border_style="green",
        padding=(1, 2),
    ))

    # Retrieval stats
    stats = response.retrieval_stats
    stat_table = Table(show_header=False, box=None, padding=(0, 2))
    stat_table.add_column(style="dim")
    stat_table.add_column(style="bold cyan")
    stat_table.add_row("After RRF fusion", str(stats.after_fusion))
    stat_table.add_row("After re-ranking", str(stats.after_reranking))
    stat_table.add_row("LLM", stats.llm_model)
    stat_table.add_row("Embedding", stats.embedding_model)

    console.print(Panel(stat_table, title="[dim]Retrieval Stats[/dim]", border_style="dim"))

    # Source chunks
    if response.sources:
        console.print("\n[bold yellow]Top Source Chunks:[/bold yellow]")
        for i, src in enumerate(response.sources[:3], 1):
            console.print(Panel(
                Text(
                    f"{src.content[:400]}{'...' if len(src.content) > 400 else ''}",
                    style="dim"
                ),
                title=(
                    f"[yellow]Source {i}[/yellow] | "
                    f"[cyan]{src.bike_model.upper()}[/cyan] | "
                    f"[green]{src.section}[/green] | "
                    f"Page {src.page_number} | "
                    f"Score: [bold]{src.relevance_score:.4f}[/bold]"
                ),
                border_style="yellow",
            ))


def main():
    parser = argparse.ArgumentParser(description="Bajaj Manual RAG — Interactive CLI")
    parser.add_argument("--bike", default="all", help="Filter by bike model")
    parser.add_argument("--section", default="all", help="Filter by manual section")
    parser.add_argument("--no-sources", action="store_true", help="Hide source chunks")
    args = parser.parse_args()

    console.print(Panel(
        "[bold cyan]🏍  Bajaj Manual RAG — Production System[/bold cyan]\n"
        "[dim]Hybrid search · Cross-encoder re-ranking · Gemini 2.0 Flash[/dim]",
        border_style="cyan",
    ))

    console.print(f"[dim]Bike filter: {args.bike} | Section filter: {args.section}[/dim]\n")

    engine = RAGEngine()
    console.print("[green]✅ RAG engine ready. Type 'exit' to quit.[/green]\n")

    while True:
        try:
            question = console.input("[bold]Question:[/bold] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        with console.status("[bold green]Searching & generating answer...[/bold green]"):
            try:
                request = QueryRequest(
                    question=question,
                    bike_model=BikeModel(args.bike),
                    section=ManualSection(args.section),
                    include_sources=not args.no_sources,
                )
                response = engine.query(request)
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                continue

        render_response(response)


if __name__ == "__main__":
    main()
