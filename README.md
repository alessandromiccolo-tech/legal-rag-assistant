# legal-rag-assistant

[![CI](https://github.com/alessandromiccolo-tech/legal-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/alessandromiccolo-tech/legal-rag-assistant/actions/workflows/ci.yml)

A local, citation-grounded question-answering assistant over legal documents. It searches five EU
regulations (GDPR, AI Act, DSA, NIS2, Data Act) plus a set of fictional client memos, answers only
from what it found, and cites every claim back to the exact article or memo.

Law firms need this particular shape of system for three reasons. **Confidentiality**: client
documents must not leave the building, so everything here runs on one machine with a local model.
**Citations**: a lawyer cannot use an answer they cannot check, so each claim points to the source
text. **Ethical walls**: a person on one client's matter must never see another client's
documents, not even a hint that they exist, so access control sits inside retrieval and is checked a
second time before the model sees anything.

> **Demo GIF:** _placeholder, to be recorded._ Suggested 30-second script:
> 1. As `public_user`, ask *"Within how many hours must a controller notify a personal data breach?"*, open the `[1]` chip and show the exact GDPR Art. 33(1) text.
> 2. Switch the retrieval mode to *BM25*, then *Hybrid + rerank*, ask again, and show how the sources change.
> 3. As `assoc_acme`, ask *"What budget did Acme's CFO request for the AI Act compliance programme?"* and show the memo citation.
> 4. Switch to `assoc_nordbank`, ask the same question, and show the plain "Not found" message.
> 5. Show the latency panel.

## Architecture

```mermaid
flowchart LR
    subgraph ingest [Ingest]
        A[EUR-Lex XHTML + memos] --> B[Parser] --> C[Structure-aware chunks] --> D[bge-m3 embeddings] --> E[(Chroma)]
        C --> F[BM25 index]
    end
    subgraph query [Query]
        Q[Question + user] --> G[ACL filter]
        G --> H[BM25] & I[Dense]
        H & I --> J[RRF fusion]
        J --> K[Optional reranker]
        K --> L{Above threshold?}
        L -- no --> N[Not found]
        L -- yes --> M[ACL re-check on prompt chunks]
        M --> O[LLM, numbered sources] --> P[Citation validator] --> R[Answer + audit log]
    end
    E -.-> I
    F -.-> H
```

Documents are split along their legal structure (one chunk per article paragraph or recital).
A question is first limited to the matters the user may see, then searched two ways (keywords and
meaning), merged, optionally re-scored by a cross-encoder, and cut by a relevance threshold. If nothing
passes, the user gets one fixed "not found" message. Otherwise the model gets only the permitted
chunks, numbered, and must cite them as `[n]`. A validator checks the numbers, and every question is
written to a JSONL audit log.

## Results

All numbers come from real runs saved in [`eval/results/`](eval/results/); the full tables, failure
cases and caveats are in [`eval/RESULTS.md`](eval/RESULTS.md). Golden set: 60 hand-checked questions
(30 single-article, 10 multi-hop, 10 unanswerable, 10 access-control). Hardware: RTX 4060 Laptop,
8 GB. Generator and judge: `qwen3:8b`.

| Mode | recall@5 | recall@10 | MRR | recall@5 multi-hop | grounded (judge) | correct (judge) | false refusal |
|---|---|---|---|---|---|---|---|
| BM25 | 0.637 | 0.738 | 0.502 | 0.150 | 0.943 | 0.886 | 0.125 |
| Dense (bge-m3) | **0.863** | **0.950** | **0.737** | **0.550** | 0.975 | 0.925 | **0.000** |
| Hybrid (RRF) | 0.750 | 0.875 | 0.613 | 0.300 | 0.949 | 0.923 | 0.025 |
| Hybrid + rerank | 0.825 | 0.925 | 0.672 | 0.400 | **1.000** | **0.973** | 0.075 |

Headline numbers:

- **Access control: 0 leaks** across every question x 4 users x 4 modes (retrieval sweep), the end-to-end access-control questions, and a load test of 10 concurrent users (100 requests, 0 errors).
- **Not-found accuracy: 1.000** on the 10 unanswerable questions in every mode. The thresholds were calibrated on the same set, so treat this as optimistic.
- **Latency** (retrieval only, GPU otherwise idle, p50): BM25 5 ms, dense 37 ms, hybrid 75 ms, hybrid + rerank 1.2 s. End to end with the LLM, about 4 to 10 s per answered question on this laptop.
- **Article-number lookups** ("GDPR Article 33(1)", 12 queries, written after seeing the main results): hybrid finds the article in the top 5 every time; BM25 alone 10/12 and dense 11/12.

What the numbers say, honestly: plain dense retrieval was best at finding the right article for natural-language questions, and hybrid search did *not* beat it here. Reranking gave the best answers but is slower. Cross-act questions are the weak spot. Judge scores come from the same model that wrote the answers, so they are probably generous; see the limitations.

## Design decisions

All 24 decisions, with alternatives and trade-offs, are in [`DECISIONS.md`](DECISIONS.md). The five I would defend first:

1. **BM25 is built only over the chunks a user may see (D9).** A single shared index would leak through its word statistics. Cost: more indexes to build and cache.
2. **Two independent access checks, failing closed (D12, D18).** One in retrieval, one on the exact chunks that go into the prompt. If either has a bug, the other still holds.
3. **One "not found" message for every cause (D13).** A missing document and a forbidden one look identical, so the refusal itself reveals nothing.
4. **The citation validator is a tripwire, not a proof (D17).** It catches invented citation numbers and uncited claims; it cannot tell whether a real citation supports the sentence. A real example is in the failure cases.
5. **Honest evaluation (D19-D23).** The golden set was checked against the corpus text by a program, retrieval is scored at article level, citations are scored strictly (with a recital-tolerant version labelled as post-hoc), and the in-sample threshold calibration is disclosed.

## Quickstart

Requirements: Python 3.12 via [uv](https://docs.astral.sh/uv/), an NVIDIA GPU with about 8 GB for comfortable speed (CPU works but is slow), and [Ollama](https://ollama.com).

**Windows (PowerShell)**

```powershell
git clone https://github.com/alessandromiccolo-tech/legal-rag-assistant
cd legal-rag-assistant
uv sync
ollama pull qwen3:8b
uv run python scripts/download_corpus.py
uv run legal-rag ingest
uv run legal-rag ask "Within how many hours must a controller notify a personal data breach?" --user public_user
uv run legal-rag serve
```

**Linux / macOS**

```bash
git clone https://github.com/alessandromiccolo-tech/legal-rag-assistant
cd legal-rag-assistant
uv sync
ollama pull qwen3:8b
uv run python scripts/download_corpus.py
uv run legal-rag ingest
uv run legal-rag ask "Within how many hours must a controller notify a personal data breach?" --user public_user
uv run legal-rag serve
```

On Linux and macOS, `uv sync` installs the default PyTorch build; the CUDA build is pinned only on Windows (D2). The first `ingest` downloads the bge-m3 model (about 2 GB).

Other commands: `uv run legal-rag eval --mode all` (full evaluation), `uv run python -m eval.load_test`, `uv run pytest -m "not slow"` (no models or downloads needed). Users and their matters are defined in [`acl.yaml`](acl.yaml). To use a hosted model instead of Ollama, set `LEGAL_RAG_LLM_PROVIDER` to `anthropic` or `openai` plus the matching API key and `LEGAL_RAG_LLM_MODEL`; those two paths exist but I have not run them against real keys.

## Limitations and next steps

- **English only, EU legislation only.** No case law, no national transposition laws, no other languages.
- **Small evaluation set.** 40 answerable questions mean one question moves a rate by 2.5 points; differences of a few points between modes are noise.
- **The judge is also the generator** (`qwen3:8b`), so scores probably favour its own style. A manual spot-check sheet is generated but I have not filled it in yet, so no number depends on it.
- **Thresholds are calibrated in-sample**; they need a held-out set before any real use.
- **Cross-act questions are weak** (recall@5 0.55 at best), and one run confidently quoted the wrong AI Act fine.
- **The citation validator cannot judge whether a citation supports its sentence.**
- **Access control is application-level.** It is not a substitute for OS or database permissions, and the BM25 index per user set is rebuilt in memory, which would need rework at firm scale.
- **Not legal advice.** Next steps: a held-out evaluation set, a bigger judge model, fine-tuned retrieval for cross-act questions, and per-document access lists instead of per-matter.

## How this was built

I designed and specified the system, reviewed it, and wrote the evaluation set (questions and expected articles). The implementation was done with Claude Code. Every metric above was produced by a run saved in `eval/results/`.

## Data and licence

- EU legal texts: © European Union, https://eur-lex.europa.eu/, reused under Commission Decision 2011/833/EU. They are not committed; `scripts/download_corpus.py` fetches them from the Publications Office.
- **Fictional memos.** The files in `data/private/` are generated for this demo. They describe no real client, matter or advice, and each carries a "FICTIONAL" banner.
- Code: MIT, see [`LICENSE`](LICENSE).
