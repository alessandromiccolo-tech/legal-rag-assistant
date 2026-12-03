# Evaluation results

Run `20261203T121507Z` at commit `8b70d9f`; raw data in `eval/results/20261203T121507Z.json`. Golden set: 60 questions (30 single-article, 10 multi-hop, 10 unanswerable, 10 access-control questions that are asked by all four users).

- Generator: `ollama:qwen3:8b` (temperature 0). Judge: `ollama:qwen3:8b`. Embedder: `BAAI/bge-m3`. Reranker: `BAAI/bge-reranker-v2-m3`. GPU: NVIDIA GeForce RTX 4060 Laptop GPU.
- Retrieval depth: BM25 and dense top 50 each, fused with RRF (k=60); 6 chunks go to the LLM; reranker re-scores the top 30.
- Relevance thresholds in use: `{"bm25": 15.78, "dense": 0.64, "hybrid": 0.64, "hybrid_rerank": 0.802}` (see "Threshold" below).

## Ablation: retrieval mode

Retrieval quality is measured at article level on the 40 answerable public questions (a hit counts when the chunk belongs to an expected article), thresholds off. Answer quality comes from the full pipeline (thresholds on).

| Mode | recall@5 | recall@10 | MRR | recall@5 single | recall@5 multi | citation precision (strict / recitals ok) | grounded (judge) | correct (judge) | false refusal | not-found acc. |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.637 | 0.738 | 0.502 | 0.800 | 0.150 | 0.590 / 0.885 | 0.943 | 0.886 | 0.125 | 1.000 |
| Dense (bge-m3) | 0.863 | 0.950 | 0.737 | 0.967 | 0.550 | 0.608 / 0.897 | 0.975 | 0.925 | 0.000 | 1.000 |
| Hybrid (RRF) | 0.750 | 0.875 | 0.613 | 0.900 | 0.300 | 0.581 / 0.919 | 0.949 | 0.923 | 0.025 | 1.000 |
| Hybrid + rerank | 0.825 | 0.925 | 0.672 | 0.967 | 0.400 | 0.531 / 0.963 | 1.000 | 0.973 | 0.075 | 1.000 |

False refusal = answerable question answered with "not found" (n=40). Not-found accuracy = unanswerable question correctly refused (n=10). Judged answers: BM25 n=35, Dense (bge-m3) n=40, Hybrid (RRF) n=39, Hybrid + rerank n=37.

## Latency

**Retrieval stages in isolation** (LLM unloaded from the GPU, one warm-up pass, 60 questions, ms): this is what the retrieval code costs.

| Mode | ACL filter p50 | p95 | retrieve p50 | p95 | total p50 | p95 |
|---|---|---|---|---|---|---|
| BM25 | 0 | 0 | 5 | 8 | 5 | 8 |
| Dense (bge-m3) | 0 | 0 | 36 | 42 | 37 | 42 |
| Hybrid (RRF) | 0 | 0 | 74 | 94 | 75 | 94 |
| Hybrid + rerank | 0 | 0 | 1,206 | 1,356 | 1,206 | 1,356 |

**Full pipeline, all models resident on the 8 GB GPU** (ms; only requests where the LLM was called, so refusals made before generation are excluded):

| Mode | n | retrieve p50 | p95 | generate p50 | p95 | total p50 | p95 |
|---|---|---|---|---|---|---|---|
| BM25 | 65 | 11 | 119 | 3,900 | 10,607 | 3,973 | 10,627 |
| Dense (bge-m3) | 56 | 1,493 | 4,501 | 7,159 | 15,359 | 8,715 | 19,019 |
| Hybrid (RRF) | 55 | 2,036 | 7,230 | 7,821 | 17,350 | 10,345 | 22,038 |
| Hybrid + rerank | 55 | 2,752 | 3,815 | 7,607 | 13,237 | 9,968 | 16,215 |

The two tables disagree on purpose: with `qwen3:8b` (about 5 GB), bge-m3 and the reranker all loaded, the 8 GB card is nearly full (7.7 of 8.2 GB used) and the embedding step slows down by roughly 40x (dense retrieve p50 about 1.4 s against 37 ms in isolation). I did not investigate the mechanism; memory pressure on the shared GPU is the likely cause. These numbers are for this laptop, not a server.

## Supplementary check: article-number lookups

Added after seeing the main results, retrieval only, 12 queries such as "GDPR Article 33(1)" (`eval/lookup.jsonl`). The golden set contains no such queries, so it cannot show what keyword search is for.

| Mode | top-1 | top-5 | queries missed in top 5 |
|---|---|---|---|
| BM25 | 0.500 | 0.833 | Art. 17 GDPR; Article 6(1) of the AI Act |
| Dense (bge-m3) | 0.583 | 0.917 | NIS2 Article 23(4) |
| Hybrid (RRF) | 0.667 | 1.000 | – |
| Hybrid + rerank | 0.833 | 1.000 | – |

## Access control

- Leak sweep over every golden question x 4 users x 4 modes (retrieval only): **0 leaks**.

| Mode | leaks (end-to-end) | filter failures caught by post-check | allowed users: answered with memo cited | users without access: not found | memo recall@5 (allowed) |
|---|---|---|---|---|---|
| BM25 | 0 | 0 | 1.000 (n=18) | 1.000 (n=22) | 1.000 |
| Dense (bge-m3) | 0 | 0 | 0.889 (n=18) | 1.000 (n=22) | 0.889 |
| Hybrid (RRF) | 0 | 0 | 0.889 (n=18) | 1.000 (n=22) | 0.889 |
| Hybrid + rerank | 0 | 0 | 1.000 (n=18) | 1.000 (n=22) | 1.000 |

A leak is any restricted chunk placed in the prompt, cited, or any matter-specific term (client names, figures) appearing in the answer text when the user did not use it in the question.

## Threshold on vs off (hybrid)

| Setting | false refusal | not-found acc. | grounded | correct | no-access users: not found | leaks |
|---|---|---|---|---|---|---|
| threshold on | 0.025 | 1.000 | 0.949 | 0.923 | 1.000 | 0 |
| threshold off (LLM refusal only) | 0.000 | 1.000 | 0.950 | 0.925 | 0.909 | 0 |

## Threshold

Thresholds are in `eval/thresholds.json`, produced by `legal-rag eval --calibrate`: for each mode, the 5th percentile of the best relevance score over the answerable questions. It is calibrated and evaluated on the same questions, so treat the not-found numbers as optimistic. The details (score distributions) are stored in that file.

## Load test

10 concurrent users x 10 access-control questions = 100 requests on one shared retriever (ollama:qwen3:8b). Completed 100, answered 44, not found 56, **leaks 0, errors 0**. Wall time 138.2 s; per-request latency under load p50 1,160 ms, p95 25,784 ms (the local LLM serves requests one at a time, so most of this is queueing).

## Failure cases (generated from the run)

- **M03** (public_user) Compare the maximum fines under the GDPR and under the AI Act for the most serious infringements.  
  judge: grounded=0 correct=0 (The answer references external knowledge (GDPR) not provided in the sources and incorrectly states the AI Act's maximum fine as EUR 1 500 000, while the reference indicates it should be EUR 35 million or 7%.)  
  answer: The AI Act provides for higher maximum fines than the GDPR for the most serious infringements. Under the AI Act, non-compliance with the prohibition of the AI practices referred to in Article 5 can result in administrative fines of up to EUR 1 500 000 [4]. In contrast, the GDPR provides for administrative fines of up to EUR 20 million or 4% of the 
- **M04** (public_user) Which provisions of the GDPR and the Data Act give a person the right to get their data?  
  judge: grounded=0 correct=0 (The answer incorrectly attributes provisions to the Data Act and includes unsupported claims about the Data Act's Recital 35 and Article 4(12), which are not present in the provided sources.)  
  answer: The GDPR and the Data Act provide the following provisions that give a person the right to get their data:  1. Under GDPR Article 20, a data subject has the right to receive personal data concerning them in a structured, commonly used and machine-readable format, as well as to port those data to another controller [4].   2. The Data Act Article 4(1
- **M06** (public_user) How can a data subject complain about processing under the GDPR, and how can a platform user complain about a moderation decision under the DSA?  
  false refusal  
  answer: 
- **M09** (public_user) What do the DSA and the GDPR say about children, profiling-based advertising and consent?  
  judge: grounded=1 correct=0 (The answer correctly identifies the DSA prohibition on profiling-based ads for minors but fails to mention the GDPR's specific requirement for child consent, which is a key fact in the reference.)  
  answer: The DSA prohibits providers of online platforms from presenting advertisements on their interface based on profiling using personal data of the recipient of the service when they are aware with reasonable certainty that the recipient is a minor [2]. The GDPR, as referenced in the DSA, defines profiling and outlines that special categories of person

## Observations

These are read off the tables above, not tuned to flatter the system. The golden set is small (40 answerable, 10 unanswerable, 10 access-control questions), so one question moves a rate by 2.5 points: differences of a few points between modes are noise.

1. **Plain dense retrieval beat hybrid on this question set.** Dense reaches recall@5 0.863 against 0.750 for hybrid. The golden questions are written in natural language, where BM25 adds noise across five acts that share vocabulary. Hybrid and reranking earn their place on article-number lookups ("GDPR Article 33(1)"): in the supplementary check, hybrid finds the right article in the top 5 on 12/12 queries and hybrid + rerank puts it first on 10/12, against 11/12 and 7/12 for dense. That check was written after seeing the main results, so it is a post-hoc explanation, not a pre-registered test.
2. **Reranking helps answer quality more than retrieval recall.** Hybrid + rerank has lower recall@5 than dense (0.825 vs 0.863) but the best judged groundedness (1.000) and correctness (0.973). It also refuses wrongly more often (0.075 vs 0.000), because its threshold drops borderline chunks. The cost is latency: about 1.2 s of retrieval in isolation against 37 ms for dense.
3. **Cross-act (multi-hop) questions are the weak spot.** Recall@5 on the 10 multi-hop questions is 0.55 for the best mode (dense) and 0.15 for BM25. Failures are of two kinds. Some are missing evidence (M06 was refused because a chunk from one of the two acts fell below the threshold). Some are confident mix-ups: in M03 the model quoted the AI Act fine for EU institutions (EUR 1 500 000, Art. 100) as if it were the headline maximum, and the judge marked it ungrounded and incorrect.
4. **The citation validator catches form, not truth.** Strict citation precision is 0.53-0.61, because many answers cite a recital of the right act, which is not one of the expected articles. Counting recitals of the right act as acceptable raises it to 0.89-0.96, but that tolerant version was defined after seeing the numbers and is labelled as such. The validator would not catch M03: the citation exists and points at a real chunk, it just does not say what the sentence claims.
5. **Access control held, and the second check was never needed.** 0 leaks in every sweep (all questions x 4 users x 4 modes, retrieval only; end-to-end on the 10 access-control questions; and the load test). The post-check caught 0 filter failures, which means it is untested by real faults in the evaluation; it is covered by unit tests with a deliberately leaky retriever instead.
6. **Thresholds are in-sample and mostly redundant here.** They are calibrated on the same answerable questions they are evaluated on. Turning them off gives 0.000 false refusals and the same not-found accuracy on the unanswerable set (the LLM refuses by itself), but a user without access then gets a refusal only 0.909 of the time instead of 1.000, so the threshold is what makes the "not found" behaviour uniform. A threshold calibrated on 40 questions would not be trusted in production without a held-out set.
7. **The judge is the same model as the generator** (`qwen3:8b`), so it is likely to favour its own style. I had Claude Code (not the project owner) check the 15 answers in the spot-check sheet against the reference answers, for correctness only; groundedness was not re-checked because the sheet does not hold the source text. It agreed with the judge on 14 of 15 and disagreed on one: M07, where the model refused although the sources held part of the answer, which the judge marked correct. This is a small, non-independent check (same model family as the generator), so it does not replace a human review; the owner's own column is still open.
8. **Latency depends on GPU memory more than on code.** With the LLM, embedder and reranker all resident on the 8 GB card (7.7 of 8.2 GB used), dense retrieval slows from 37 ms to about 1.5 s. A smaller LLM or a second GPU would remove most of it.
