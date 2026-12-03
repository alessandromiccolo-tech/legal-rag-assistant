# legal-rag-assistant

Work in progress. A local, citation-grounded Q&A assistant over legal documents, with hybrid
retrieval, per-matter access control and an evaluation harness. The full README is written
at the end, from real results.

## Data

- EU legal texts: © European Union, https://eur-lex.europa.eu/ — reuse under Commission
  Decision 2011/833/EU. Not committed; fetched by `scripts/download_corpus.py`.
- `data/private/` holds **fictional** law-firm memos generated for a demo. They describe no
  real client, matter or advice.
