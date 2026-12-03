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

## D4. Download through the Publications Office Cellar, not the EUR-Lex HTML page
- **Choice:** `scripts/download_corpus.py` fetches `publications.europa.eu/resource/celex/<CELEX>` (the official machine-access resolver). It returns the same Official Journal text as XHTML.
- **Alternatives:** the URL pattern `eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:...`; spoofing a browser to get past the block; saving pages by hand.
- **Why:** the EUR-Lex page answers scripts with an AWS WAF challenge (HTTP 202, empty body). Getting around a bot challenge is not something I want in a public repo, and Cellar is the supported route for programs. The script also fails loudly on an empty body.
- **Trade-off:** the text is the Official Journal version of each act as served by Cellar, which may differ in minor ways from the consolidated version shown on EUR-Lex. Citation links still point to the human-readable EUR-Lex page (`source_url`), where the same element ids (`art_17`, `017.001`) exist.

## D5. Parse the structure from element ids, not from text patterns
- **Choice:** recitals are `div#rct_N`, articles `div#art_N`, numbered paragraphs `div#NNN.NNN`. Articles with no numbered paragraphs (definitions, one-paragraph articles) become one unit.
- **Alternatives:** regex over the flattened text ("Article 17", "1.   The..."); an LLM to segment.
- **Why:** ids are exact and deterministic. The counts agree with the acts: GDPR 99 articles / 173 recitals, AI Act 113 / 180, DSA 93 / 156, NIS2 46 / 144, Data Act 50 / 119 (checked in the data, not assumed).
- **Trade-off:** tied to the Publications Office markup. If it changes, the parser breaks loudly (counts tests) rather than silently.

## D6. Chunk = one paragraph (or whole short article); long units split at list items
- **Choice:** one chunk per article paragraph and per recital. A unit over 1,800 characters is split at line (list item) boundaries, falling back to sentences. Every part repeats a header: act name, article, paragraph, title.
- **Alternatives:** fixed-size sliding windows; one chunk per whole article.
- **Why:** a citation must point at something a lawyer recognises ("Art. 33(1)"). Windows cut across paragraphs and make exact citation impossible. Whole articles (some are 10+ paragraphs) dilute the embedding and BM25 signal. The header lets BM25 match queries like "Article 17".
- **Trade-off:** a few long definitions (e.g. GDPR Art. 4) split into parts; a recital over the limit is kept whole (recitals are not split, as the spec asks). Cross-paragraph context is not in the chunk.
  Result on the real corpus: 2,692 chunks, median 580 characters, max 1,936.

## D7. Private memos are fictional, committed, and indexed as one chunk each
- **Choice:** 12 invented memos in `data/private/`, front-matter with `matter_id`, banner "FICTIONAL – generated for a demo" on disk but removed from the indexed text, so it cannot leak into answers or citations.
- **Alternatives:** real-looking documents without a banner (risky in a public repo).
- **Why:** they exist only to demonstrate ethical walls, so each carries details (dates, amounts, names) that appear nowhere in EU law. A leak is then detectable by simple string matching in the eval.
- **Trade-off:** every legal statement in a memo was checked against the parsed article text, but they are invented documents, not examples of real firm advice.

## D8. Hybrid retrieval = BM25 + dense fused with Reciprocal Rank Fusion (k=60)
- **Choice:** each retriever returns its top 50; RRF scores `sum 1/(60 + rank)`; the top k are kept.
- **Alternatives:** weighted sum of normalised scores; dense only; a learned fusion.
- **Why:** BM25 scores (0–40) and cosine similarities (0–1) live on different scales, so mixing them needs a tuned weight that would be fitted on a small eval set. RRF uses ranks only, has one parameter with a well-known default, and rewards a chunk that both retrievers like.
- **Trade-off:** RRF throws away score magnitude, so its score cannot say "this is not relevant". That is why the threshold (D10) is not taken from the fused score.

## D9. BM25 is built only over the chunks the user may see
- **Choice:** the BM25 index is created per allowed-matter set (cached), not once globally with a filter on top.
- **Alternatives:** one global BM25 and drop forbidden results afterwards.
- **Why:** BM25 scores depend on corpus-wide statistics (document frequency). With a global index the scores of public chunks would be influenced by the text of restricted memos; in principle that is a side channel about documents the user must not know exist. Per-set indexes remove it. The corpus is small (2,692 chunks) so building one takes well under a second and is cached.
- **Trade-off:** memory grows with the number of distinct access sets. Fine for four users, would need rethinking for thousands of matters. The dense side uses a metadata filter inside Chroma, which does not have this problem.

## D10. The relevance threshold is per mode and applied to a comparable score
- **Choice:** bm25 uses the raw BM25 score; dense and hybrid use the best cosine similarity (hybrid computes it for BM25-only hits too); hybrid+rerank uses the cross-encoder score. Thresholds are in `settings.thresholds`, empty by default (= off).
- **Alternatives:** threshold on the RRF score (meaningless, see D8); one global number.
- **Why:** each mode answers "is anything here actually relevant?" on a different scale, so one number cannot work. The values are calibrated in M5 on the unanswerable eval questions; until then nothing is filtered, and I do not guess numbers.
- **Trade-off:** four thresholds to maintain, and they depend on the embedding model.

## D11. bge-m3 in fp16 on the GPU, truncated at 512 tokens; the index remembers its embedder
- **Choice:** `BAAI/bge-m3`, half precision on CUDA, `max_seq_length=512`. The Chroma collection stores the embedder name and refuses to be updated by a different one.
- **Alternatives:** smaller English-only model; full 8192-token context.
- **Why:** bge-m3 is the model the brief asks for. Chunks are at most about 2,000 characters (about 500 tokens), so 512 covers almost everything and keeps memory low on 8 GB. Mixing vectors from two models in one index silently ruins retrieval, so it fails loudly instead.
- **Trade-off:** the few recitals longer than 512 tokens are truncated for embedding (BM25 still sees all of the text).
