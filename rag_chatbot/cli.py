"""Command line interface.

    python -m rag_chatbot.cli ingest sample_docs/
    python -m rag_chatbot.cli ask "How many vacation days do new employees get?"
    python -m rag_chatbot.cli chat
    python -m rag_chatbot.cli serve
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

app = typer.Typer(help="RAG knowledge base chatbot", no_args_is_help=True)
console = Console()


def _kb():
    from rag_chatbot.service import KnowledgeBase

    return KnowledgeBase()


@app.command()
def ingest(path: Path = typer.Argument(..., exists=True, help="File or directory to ingest")):
    """Ingest a file or every supported file in a directory."""
    kb = _kb()
    results = kb.ingestion.ingest_directory(path) if path.is_dir() else [kb.ingestion.ingest_file(path)]
    table = Table("Document", "Chunks", "Status")
    for r in results:
        table.add_row(r.record.filename, str(r.record.num_chunks), "unchanged" if r.skipped else "indexed")
    console.print(table)
    console.print(f"Index now holds [bold]{kb.index.size}[/bold] chunks.")


@app.command("list")
def list_docs():
    """List ingested documents."""
    table = Table("ID", "Document", "Type", "Chunks", "Ingested")
    for r in _kb().ingestion.list_documents():
        table.add_row(r.doc_id, r.filename, r.file_type, str(r.num_chunks), r.ingested_at[:19])
    console.print(table)


@app.command()
def delete(doc_id: str):
    """Delete a document from the index."""
    console.print("deleted" if _kb().ingestion.delete(doc_id) else "[red]not found[/red]")


@app.command()
def reset(yes: bool = typer.Option(False, "--yes", help="Skip confirmation")):
    """Remove every document from the index."""
    if yes or typer.confirm("Delete the entire index?"):
        _kb().ingestion.reset()
        console.print("Index cleared.")


def _print_response(resp, show_sources: bool = True):
    console.print(Markdown(resp.answer))
    if show_sources and resp.sources:
        console.print()
        for s in resp.sources:
            loc = s.source + (f" p.{s.page}" if s.page else "") + (f" § {s.section}" if s.section else "")
            console.print(f"  [dim][{s.index}] {loc} (score {s.score:.2f})[/dim]")


@app.command()
def ask(question: str, sources: bool = typer.Option(True, help="Show cited sources")):
    """Ask a single question."""
    _, resp = _kb().ask(question)
    _print_response(resp, sources)


@app.command()
def chat():
    """Interactive multi-turn chat. Type 'exit' to quit, 'reset' to forget history."""
    kb = _kb()
    session = None
    console.print(f"[bold]Knowledge base chat[/bold] ({kb.chain.mode} mode, {kb.index.size} chunks). Type 'exit' to quit.")
    while True:
        try:
            q = console.input("\n[bold cyan]you ›[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q.lower() == "reset":
            session = None
            console.print("[dim]history cleared[/dim]")
            continue
        if q:
            session, resp = kb.ask(q, session)
            console.print("[bold green]bot ›[/bold green]")
            _print_response(resp)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    """Run the web UI and REST API."""
    import uvicorn

    uvicorn.run("rag_chatbot.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
