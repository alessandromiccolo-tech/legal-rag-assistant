"""Command line entry point. Subcommands are added milestone by milestone."""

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


if __name__ == "__main__":
    app()
