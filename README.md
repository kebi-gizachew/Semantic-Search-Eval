# Semantic-Search-Eval

Compare **TF-IDF keyword retrieval** with **sentence-transformer semantic retrieval** on a small labelled corpus, using Hit Rate@3 and MRR@3. Two hybrid methods (weighted score fusion and Reciprocal Rank Fusion) are evaluated on the same queries.

This is a self-contained academic IR assignment, not an externally sourced benchmark.

## Retrieval approaches

- **TF-IDF.** `sklearn` `TfidfVectorizer` (lowercase, English stop words) fitted on documents only. Queries are transformed with the fitted vocabulary. Ranking uses cosine similarity. Documents with score 0 (no shared terms) are not returned.
- **Semantic search.** `sentence-transformers` model `all-MiniLM-L6-v2` on CPU. Document embeddings are computed once, L2-normalised, and reused. Query embeddings use the same normalisation; cosine similarity is a dot product.
- **Weighted hybrid.** Min-max scaled semantic and TF-IDF scores combined as `alpha * semantic + (1 - alpha) * TF-IDF`. The headline run uses `alpha = 0.5`.
- **Reciprocal Rank Fusion (RRF).** `sum 1/(c + rank)` with `c = 60`. TF-IDF contributes only when its score is positive.

## Dataset

| Split | Count | Notes |
| --- | --- | --- |
| Documents | 32 | Short encyclopedic passages (`id`, `title`, `text`) in `data/documents.json` |
| Queries | 12 | Types: keyword (3), semantic (6), multi-concept (3) |
| Labels | 1–2 relevant documents per query | IDs in `data/queries.json` |

Do not regenerate these files; they are the assignment corpus.

## Project structure

```
.
├── data/                  documents.json, queries.json
├── src/                   retrieval and evaluation modules
├── main.py                experiment runner
├── tests/                 metric, dataset, and ranking tests
├── results/               CSVs, figures, failure evidence
├── reports/               academic report and presentation notes
└── notebooks/             original environment smoke-test notebook
```

## Installation

Python 3.10+ recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
```

The first semantic-search run downloads `all-MiniLM-L6-v2` from Hugging Face (CPU).

## How to run

```bash
python main.py
```

Optional flags: `--k 3`, `--alpha 0.5`, `--rrf-c 60`, `--no-figures`.

Tests:

```bash
python -m pytest tests -q
```

## Where results are saved

- `results/baseline_per_query.csv` — TF-IDF and semantic per query
- `results/hybrid_per_query.csv` — weighted hybrid and RRF per query
- `results/comparison_per_query.csv` — side-by-side rankings
- `results/improvement_summary.csv` — aggregate Hit Rate@3 and MRR@3
- `results/failure_evidence.md` — actual top-3 lists for failure queries
- `results/figures/` — comparison charts

## Report

The write-up is in `reports/report.md`. Failure cases, appendix tables, and presentation notes are in the same folder.
