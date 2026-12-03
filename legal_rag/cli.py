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
    user: str = typer.Option("public_user", help="Who is asking (see acl.yaml)"),
    mode: str = typer.Option("hybrid", help="bm25 | dense | hybrid | hybrid_rerank"),
    k: int = typer.Option(6, help="How many chunks to use as sources"),
    retrieval_only: bool = typer.Option(False, help="Print the retrieved chunks, skip the LLM"),
) -> None:
    """Answer a question from the documents the user may see, with citations."""
    from legal_rag.acl import NOT_FOUND, Acl, UnknownUserError
    from legal_rag.audit import AuditLog
    from legal_rag.config import get_settings
    from legal_rag.embedding import CrossEncoderReranker, make_embedder
    from legal_rag.generate import LLMError, make_llm
    from legal_rag.pipeline import answer_question, retrieve_for_user
    from legal_rag.retrieve import Retriever

    s = get_settings()
    acl = Acl.load(s.acl_file)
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
    audit = AuditLog(s.audit_log)
    try:
        if retrieval_only:
            res = retrieve_for_user(r, acl, user, question, mode, k, s.thresholds, audit)
            if not res.found:
                typer.echo(NOT_FOUND)
                return
            for i, h in enumerate(res.hits, 1):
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
            typer.echo(f"\n{res.latency_ms['total']:.0f} ms")
            return
        llm = make_llm(s.llm_provider, s.llm_model, s.ollama_url, s.llm_timeout_s, s.llm_retries)
        out = answer_question(r, acl, llm, user, question, mode, k, s.thresholds, audit)
    except UnknownUserError:
        typer.echo(NOT_FOUND)
        raise typer.Exit(1) from None
    except LLMError as e:
        typer.echo(f"The language model is unavailable: {e}", err=True)
        raise typer.Exit(2) from None

    if out.outcome == "not_found":
        typer.echo(NOT_FOUND)
        return
    typer.echo(out.answer)
    typer.echo("\nSources:")
    for c in out.report.citations:
        typer.echo(f"  [{c.n}] {c.label} - {c.title}\n      {c.url}")
    if out.report.invalid:
        typer.echo(f"\n! Citations to non-existent sources: {out.report.invalid}")
    for sent in out.report.uncited_claims:
        typer.echo(f"\n! Claim without citation: {sent}")
    typer.echo(f"\n{out.disclaimer}")
    stages = " ".join(f"{k_}={v:.0f}" for k_, v in out.latency_ms.items())
    typer.echo(f"[{out.model}] ms: {stages}")


@app.command("eval")
def eval_cmd(
    mode: str = typer.Option("all", help="all | bm25 | dense | hybrid | hybrid_rerank"),
    calibrate: bool = typer.Option(False, help="Only (re)calibrate the relevance thresholds"),
    no_generation: bool = typer.Option(False, help="Retrieval metrics only (no LLM, fast)"),
    no_judge: bool = typer.Option(False, help="Skip the LLM-as-judge"),
) -> None:
    """Run the evaluation on eval/golden.jsonl and save raw results to eval/results/."""
    import sys

    from legal_rag.config import ROOT

    sys.path.insert(0, str(ROOT))
    from eval.run_eval import main as run

    run(mode, calibrate_only=calibrate, no_gen=no_generation, no_judge=no_judge)


@app.command()
def serve(port: int = typer.Option(8501, help="Port for the web UI")) -> None:
    """Start the Streamlit web UI."""
    import subprocess
    import sys

    from legal_rag.config import ROOT

    app_file = ROOT / "app" / "streamlit_app.py"
    raise typer.Exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(port)]
        )
    )


if __name__ == "__main__":
    app()
