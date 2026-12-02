# retrieval-eval-lite

A small offline tool that scores three ways of searching a help center: BM25, a toy vector search, and the two fused with Reciprocal Rank Fusion (RRF). It reports Recall@k and MRR on a golden set of questions.

Independent demo, not affiliated with INDI Staffing Services (cliente não diz). It was written as a sample of how I check retrieval quality before changing a RAG pipeline.

## Run it

Python 3.10+, no runtime dependencies.

```bash
pip install -e .
retrieval-eval            # prints the table
retrieval-eval --json -k 5
```

Use your own data with `--corpus` and `--golden`. Both are JSONL files. The corpus has `{"id", "text"}` lines. The golden file has `{"id", "question", "relevant": [doc ids]}` lines.

The data in `data/` is invented example data: 20 short help-center articles (10 topics, each in Portuguese and English) and 20 questions.

## What it showed

On the example set, with k=3:

| system | Recall@3 | MRR |
|---|---|---|
| bm25 | 0.90 | 0.82 |
| ngram (toy vector) | 0.95 | 0.93 |
| rrf | 0.90 | 0.89 |

Fusion did not beat the toy vector search here. One question, "is yearly billing cheaper", failed in all three systems. The article says "annual" and "discount", and no word or letter pattern is shared. A model that knows meaning might catch it. I did not test one.

## What was tested

- 10 automated tests, run offline with `pytest -q`, also run in CI (`.github/workflows/test.yml`).
- Accent stripping, trigram building, BM25 ranking, RRF ordering, both metrics, input checks, and the JSON output.
- The shipped data: every golden answer points to a real document, and the scores stay in range.

## What was not tested

- No real embedding model. The "ngram" retriever is TF-IDF over character trigrams. It only stands in for a vector search, so its numbers say nothing about real embeddings.
- No large corpus and no timing. The code scores every document on every query.
- Twenty questions is too few for a firm ranking of the three systems. The gaps between them are one or two questions.
- Real user questions, typos beyond a few letters, and other languages.
