# Design decisions

Each entry: the choice, the alternatives, why, and the trade-off.

## D1. Python 3.12 pinned through uv, not the system Python 3.14
- **Choice:** `.python-version` = 3.12, managed by `uv`. The project accepts Python >= 3.11.
- **Alternatives:** use whatever Python is installed (3.14 here).
- **Why:** torch, chromadb and sentence-transformers publish wheels for 3.12 first; 3.14 often has none, which means source builds or failures.
- **Trade-off:** contributors need `uv` (or any Python 3.11/3.12) instead of "just python".

## D2. CUDA build of torch pinned explicitly on Windows
- **Choice:** `[tool.uv.sources]` sends `torch` to the PyTorch cu128 index on Windows only.
- **Alternatives:** plain `pip install torch` (default PyPI wheel).
- **Why:** on Windows the default PyPI wheel is CPU-only. bge-m3 and the reranker would silently run on the CPU and the latency numbers in the eval would be wrong. Linux PyPI wheels already include CUDA, so no override there (keeps CI simple).
- **Trade-off:** the lockfile is bigger and Windows installs download ~3 GB of CUDA libs.

## D3. Typer app has an explicit callback
- **Choice:** an empty `@app.callback()` on the CLI.
- **Why:** with a single subcommand Typer collapses it into the root command, so `legal-rag version` breaks. The callback keeps subcommand syntax stable as commands are added.
