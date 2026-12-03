"""Command line entry point."""

from __future__ import annotations

import time

import typer

app = typer.Typer(
    help="legal-rag: citation-grounded Q&A over legal documents", no_args_is_help=True
)


@app.callback()
def main() -> None:
    """legal-rag command group (keeps subcommands addressable even with a single command)."""


@app.command()
def version() -> None:
    """Print the package version."""
    from legal_rag import __version__

    typer.echo(__version__)


@app.command()
def ingest(
    show_progress: bool = typer.Option(True, help="Show the embedding progress bar"),
) -> None:
    """Parse the corpus and update the index; only changed chunks are re-embedded."""
    from legal_rag.chunking import build_corpus
    from legal_rag.config import get_settings
    from legal_rag.embedding import make_embedder
    from legal_rag.index import build_index

    s = get_settings()
    raw = s.data_dir / "raw"
    if not (raw / "GDPR.html").exists():
        typer.echo("No corpus found. Run: uv run python scripts/download_corpus.py", err=True)
        raise typer.Exit(1)
    t0 = time.perf_counter()
    chunks = build_corpus(raw, s.data_dir / "private")
    typer.echo(f"parsed {len(chunks)} chunks in {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    embedder = make_embedder(s.embed_model, s.embed_batch_size)
    stats = build_index(chunks, embedder, s.index_dir, show_progress=show_progress)
    typer.echo(
        f"index: +{stats.added} added, ~{stats.updated} updated, -{stats.removed} removed, "
        f"{stats.unchanged} unchanged ({time.perf_counter() - t0:.1f}s)"
    )


@app.command()
def ask(
    question: str,
    mode: str = typer.Option("hybrid", help="bm25 | dense | hybrid | hybrid_rerank"),
    k: int = typer.Option(5, help="How many chunks to show"),
    matter: list[str] = typer.Option(
        [], help="Dev only until access control lands (M3): extra matter ids to search"
    ),
) -> None:
    """Retrieve the most relevant chunks (retrieval only for now; answers come in M4)."""
    from legal_rag.config import get_settings
    from legal_rag.embedding import CrossEncoderReranker, make_embedder
    from legal_rag.retrieve import Retriever, apply_threshold

    s = get_settings()
    embedder = make_embedder(s.embed_model, s.embed_batch_size)
    reranker = CrossEncoderReranker(s.rerank_model) if mode == "hybrid_rerank" else None
    r = Retriever.open(
        s.index_dir,
        embedder,
        reranker=reranker,
        rrf_k=s.rrf_k,
        candidate_k=s.candidate_k,
        rerank_top=s.rerank_top,
    )
    matters = frozenset({"public", *matter})  # safe by default: public law only
    t0 = time.perf_counter()
    hits = apply_threshold(r.search(question, mode, k, matters), mode, s.thresholds)
    ms = (time.perf_counter() - t0) * 1000
    if not hits:
        typer.echo("Not found in the documents you can access.")
        return
    for i, h in enumerate(hits, 1):
        extra = " ".join(
            f"{n}={v:.3f}"
            for n, v in [
                ("bm25", h.bm25_score),
                ("dense", h.dense_score),
                ("rerank", h.rerank_score),
            ]
            if v is not None
        )
        typer.echo(f"\n[{i}] {h.chunk.label}  score={h.score:.4f} {extra}")
        typer.echo("    " + h.chunk.body[:400].replace("\n", "\n    "))
    typer.echo(f"\n{ms:.0f} ms")


if __name__ == "__main__":
    app()
