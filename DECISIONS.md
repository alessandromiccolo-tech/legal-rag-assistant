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

## D12. Two independent ACL checks, built to fail closed
- **Choice:** (1) the retrieval filter (`matters_for` -> Chroma `where` + per-set BM25) and (2) a `post_check` right before generation that re-tests every chunk with a separate function (`can_see`). Anything the second check drops is logged as a warning and recorded in the audit log.
- **Alternatives:** filter only inside retrieval; filter only afterwards.
- **Why:** filtering only afterwards leaks through ranking and scores; filtering only inside retrieval puts all trust in one code path (a refactor of the `where` clause could silently open the wall). Two checks that do not share code mean one bug is not enough. A test replaces the retriever with one that ignores the filter and proves that the post-check still stops the leak.
- **Trade-off:** a few lines of duplicated logic. Everything fails closed: unknown user, unknown matter or empty matter id means no access.

## D13. One "not found" message for every cause
- **Choice:** the user always gets `Not found in the documents you can access.`, whether nothing matched, the relevance threshold rejected everything, or the only relevant documents are restricted. An unknown user gets the same message. Restricted chunk ids exist only in the audit log (`acl_drops`), never in the response object the UI renders.
- **Alternatives:** "no access to this matter" messages (helpful, but they confirm that the matter exists).
- **Why:** the brief is explicit that a user must not learn that a restricted document exists. Telling someone "this is restricted" is itself the leak.
- **Trade-off:** a legitimate user who is simply missing a grant gets no hint why; they have to ask the matter partner. That is the correct behaviour for an ethical wall.

## D14. The audit log records failures, and the retriever is thread-safe
- **Choice:** one JSONL line per question with user, question, mode, retrieved and cited chunk ids, latency per stage, model, ACL drops, outcome (`answered`, `not_found`, `error`) and the error class. Writes are serialised with a lock. The BM25 cache and the query encoder are locked too.
- **Alternatives:** log only successes; rely on the OS for append atomicity.
- **Why:** errors (including attempts by unknown users) are exactly what an auditor wants to see. The Streamlit app and the M5 load test (10 concurrent users) call the same retriever from several threads.
- **Trade-off:** the encoder lock means concurrent queries are embedded one at a time. Query embedding is a few milliseconds, and it avoids GPU contention; generation is the real bottleneck.

## D15. Local LLM through Ollama with the model's "thinking" off, temperature 0, bounded retries
- **Choice:** `qwen3:8b` via Ollama's `/api/chat` with `think: false`, `temperature: 0`, an 8,192-token context, a request timeout and 3 attempts with exponential backoff on connection errors, timeouts, 429 and 5xx (not on other 4xx). Anthropic and OpenAI providers exist behind `LEGAL_RAG_LLM_PROVIDER` and their API-key variables; they use plain HTTPS calls, add no dependency, and have only been exercised with mocked HTTP in the tests (no key was used).
- **Alternatives:** leave thinking on; stream tokens; use an SDK per provider.
- **Why:** with thinking on, a reasoning model spends seconds producing hidden text that we would discard, and it can leak `<think>` blocks into the answer. Temperature 0 makes eval runs repeatable. Failing 4xx immediately avoids hammering a server that has rejected the request.
- **Trade-off:** no thinking means slightly less careful reasoning on multi-step questions. A cold first call takes about 40 s while the model loads into VRAM.

## D16. The model may refuse with a token; every refusal becomes the same "not found"
- **Choice:** the prompt tells the model to answer exactly `INSUFFICIENT_SOURCES` when the sources do not contain the answer. The application turns that into the standard not-found message and records outcome `not_found`.
- **Alternatives:** let the model write its own refusal text.
- **Why:** free-text refusals vary and may mention what the sources are; a token is easy to detect and keeps the user-facing message identical to every other not-found case (D13).
- **Trade-off:** a model that ignores the instruction and rambles will not be caught by this.

## D17. The citation validator is a tripwire, and it has a known blind spot
- **Choice:** it checks that every `[n]` maps to a source we supplied, and flags sentences that look like legal claims (modal verbs, rights, penalties, amounts, deadlines, article references) but carry no marker. Problems are reported to the user, never hidden or silently repaired.
- **Alternatives:** an NLI/LLM check that each sentence is entailed by its cited source.
- **Why:** it is cheap, deterministic and runs on every answer. An entailment check is the right next step but costs another model call per sentence; the eval's LLM judge covers it offline instead.
- **Known failure (seen in a manual run):** asked for the maximum fine for prohibited AI practices, the model correctly cited Art. 99(3) (EUR 35 million / 7 %) but also added "up to EUR 1,500,000" from Art. 100(2), which is the fine regime for Union institutions. Both citations exist, so the validator passes it. It will go into the golden set and RESULTS.md as a groundedness failure.
- **Trade-off:** the heuristic misses claims phrased without trigger words and can flag harmless sentences.

## D18. Last ACL gate sits on the exact chunks that go into the prompt
- **Choice:** `answer_question` re-runs `post_check` on the final list right before building the prompt, in addition to the check at the end of retrieval.
- **Why:** the brief asks for a second check "right before generation". Putting it on the very list that is formatted into the prompt means no later code change in between can reintroduce a restricted chunk. A test with a retriever that ignores the filter shows restricted text never appears in the prompt.
- **Trade-off:** a second, cheap pass over at most six chunks.

## D19. Golden set checked against the corpus by a program, then read by me
- **Choice:** every answerable question lists the expected article(s) and one or more `evidence` strings that must occur in the text of those articles; `eval/golden.py::verify` fails otherwise. I also read the printed passages. Writing the set caught three of my own mistakes: wrong wording for two evidence strings, and one question (S29) that matched Data Act Art. 3(1) as well as Art. 4(1), which I rewrote.
- **Alternatives:** trust the question author; let an LLM generate and label questions.
- **Why:** an eval whose answers are wrong measures nothing. An LLM-written set would test the system against its own kind of mistakes.
- **Trade-off:** 60 questions from one author is small and reflects my view of what is hard. Expect confidence intervals of several percentage points; differences smaller than that between modes are noise.

## D20. Retrieval is scored at article level; citations are scored strictly
- **Choice:** a retrieved chunk is a hit if it belongs to an expected article (any paragraph or part), or to the expected memo. Citation precision counts a citation as correct only if it points at an expected article; a citation to a recital or a different (even related) article counts as wrong.
- **Alternatives:** paragraph-level matching; counting relevant recitals as correct.
- **Why:** paragraph labels are not always clear from the question, and many answers legitimately span paragraphs. Strict citation scoring is deliberately harsh so the number cannot flatter the system.
- **Trade-off:** citation precision is a lower bound; a model that cites a relevant recital is penalised.

## D21. Relevance thresholds calibrated on the golden set (5th percentile), disclosed as in-sample
- **Choice:** for each mode, the threshold is the 5th percentile of the best relevance score over answerable questions, so retrieval alone refuses at most about 5 % of answerable ones. The unanswerable questions then show how many are caught. Values and score distributions are saved in `eval/thresholds.json`. Hybrid uses the cosine of the dense embedding (see D10), so its threshold equals dense's.
- **Alternatives:** pick the threshold that maximises accuracy on the unanswerable questions (overfits to 10 questions); a held-out split (too few questions).
- **Why:** anchoring on the answerable side keeps the false-refusal cost explicit and does not tune on the 10 unanswerable questions. The model's own refusal (D16) is a second line of defence, and the run includes a "threshold off" variant to show what the threshold adds.
- **Trade-off:** same questions for calibration and evaluation, so the not-found numbers are optimistic. A new embedding model needs recalibration.

## D22. LLM-as-judge: strict rubric, local model, bias reported, manual spot-check sheet
- **Choice:** the judge (default `qwen3:8b`, JSON output) sees the exact sources the generator saw, the question, the answer and a hand-written reference, and returns two separate 0/1 grades: grounded (every statement supported by the sources, no mixing in rules from another context) and correct (contains the reference fact, contradicts nothing). The run writes a CSV of 15 randomly chosen answers with empty manual columns for me to fill in.
- **Alternatives:** a hosted judge model (needs a key and sends data out); string matching only.
- **Why:** everything must run offline. Binary grades with one-line reasons are easier to audit than 1–5 scores.
- **Trade-off:** the judge and the generator are the same model, so the judge probably favours its own phrasing (self-preference) and shares its blind spots. The manual sheet is the check on this; the observations in RESULTS.md state how many I reviewed.

## D23. Leak definition used in the eval
- **Choice:** a leak is (a) a restricted chunk in the prompt sources, (b) a restricted chunk cited, or (c) a matter-specific term (client name, figure, person) in the answer text that the user did not write in the question. The terms are checked at start-up not to occur in any public chunk. Separately, `filter failures caught by post-check` counts chunks the retrieval filter let through and the second gate removed; these must also be 0 in normal operation, otherwise the first filter has a bug.
- **Why:** it follows the brief ("retrieved, cited or mentioned"). The question-echo exception avoids counting a user's own words back to them.
- **Trade-off:** term matching only catches mentions of facts I listed. A paraphrase of restricted content with none of those words would pass; the prompt never contains restricted text for such users, which is the stronger guarantee.

## D24 – The UI never explains a refusal

**Choice:** the Streamlit page shows the same "Not found in the documents you can access." message for every cause, and never displays the access-check drops (those go only to the audit log). The reranker is loaded the first time someone picks that mode.
**Alternatives:** show "some results were hidden because of permissions" (friendlier, but tells the user a restricted document exists); load every model at start-up (simpler, but the reranker plus the LLM nearly fill the 8 GB card).
**Why:** the brief says a user must not get even a hint about matters they cannot see. A hint is information.
**Trade-off:** a user who is simply missing a document gets no help working out why; the first reranked question is slower.
