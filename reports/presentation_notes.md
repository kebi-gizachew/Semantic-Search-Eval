# Presentation notes (10–15 minutes)

Speak from this outline. Numbers are from the last `python main.py` run. Charts: `results/figures/`.

## 1. Motivation (about 1 minute)

Search engines must decide which documents to show first. Two standard ideas:

- **Keywords:** documents that share rare terms with the query.
- **Meaning:** documents whose embedding is close to the query embedding.

The project asks which idea works on a small labelled collection, using the same cut-off an instructor can check by hand: the top three results.

## 2. Dataset and query design (about 1.5 minutes)

- 32 short original passages, not a public IR benchmark.
- 12 queries, each with one or two labelled document IDs.
- Three query types, written on purpose:
  - **keyword** — distinctive terms (example: “chlorophyll light reactions glucose”).
  - **semantic** — paraphrase (example: “why are cities hotter than the countryside”).
  - **multi_concept** — two documents are relevant (example: solar *and* wind into the grid).

Emphasise: labels were not edited after seeing scores.

## 3. Architecture (about 1 minute)

```
documents.json ──► TfidfSearch          ──► rankings
              └──► SemanticSearch       ──► rankings
                       │
                       └──► HybridSearch (weighted or RRF)
queries.json ──► evaluate.py  (Hit@3, MRR@3, same k for every system)
main.py writes results/*.csv and figures
```

Point at `src/tfidf_search.py`, `src/semantic_search.py`, `src/hybrid.py`, `src/evaluate.py`. `main.py` does not reimplement ranking.

## 4. TF-IDF (about 1.5 minutes)

1. Fit IDF and document vectors on the **collection only**.
2. Turn the query into a vector with that same vocabulary (`transform`, never `fit` on queries).
3. Cosine similarity → sort.
4. Drop zeros: no shared terms means “not a keyword match.”

Limitations to name: stop words, no stemming in the baseline, and queries whose words never appear.

## 5. Semantic search (about 1.5 minutes)

Model: `all-MiniLM-L6-v2`, CPU.

1. Encode each document once (title + text), L2-normalise, store.
2. Encode the query the same way.
3. Cosine = dot product of unit vectors.
4. Always returns three documents.

Intuition: “qubit” and “qubits” land nearby even if TF-IDF treats them as different words.

## 6. Evaluation metrics (about 1 minute)

For each query, look at the top three:

- **Hit Rate@3:** 1 if any labelled ID appears, else 0. Then average.
- **MRR@3:** 1 / rank of the first labelled ID, or 0. Rank 1 → 1; rank 2 → 0.5; rank 3 → 0.333.

If two documents are relevant, only the better-placed one counts for MRR.

## 7. Experimental comparison (about 2 minutes)

Show `hit_rate_comparison.png` and `mrr_comparison.png`.

| Method | Hit@3 | MRR@3 |
| --- | ---: | ---: |
| TF-IDF | 0.833 | 0.778 |
| Semantic | 1.000 | 1.000 |
| Weighted hybrid, α=0.5 | 1.000 | 1.000 |
| RRF, c=60 | 1.000 | 1.000 |

Say out loud: **10/12** TF-IDF hits versus **12/12** for semantic. Semantic’s MRR is 1.0 because every labelled document is rank 1. Do not over-claim: 12 queries, ceiling effect.

Optional: `query_type_comparison.png` — TF-IDF’s keyword type is 0.667 because of q04.

## 8. Failure cases (about 2.5 minutes)

Walk through three **real** rankings.

**Live example A — keyword success (q01)**

- Query: “chlorophyll light reactions glucose”
- TF-IDF top-3: d01 (0.338), d02, d30 — correct at rank 1.
- Semantic top-3: d01 (0.660), d02, d06 — also rank 1.

**Live example B — TF-IDF miss (q02)**

- Query: “how do living cells turn food into usable energy”
- Need: d02 Cellular respiration
- TF-IDF: diabetes, coral, photosynthesis; respiration is rank **4**
- Semantic: respiration first (0.576)

**Live example C — empty keyword list (q04)**

- Query: “qubit superposition entanglement”
- Document says *qubits / superpositions / entangled*
- TF-IDF returns **nothing**
- Semantic: d29 first (0.600)

If time: q12, aqueducts at TF-IDF rank 3 because only *water* overlaps; wind turbines match *moving*.

## 9. Hybrid experiment and trade-offs (about 1.5 minutes)

- Weighted sum after min-max scaling, α=0.5 chosen **before** looking at these 12 scores.
- RRF uses ranks, not raw scores; TF-IDF zeros do not get a rank.
- Result: both hybrids match semantic (1.000 / 1.000). They fix TF-IDF; they do not beat embeddings here.
- Alpha sweep (exploratory): α=0.25 already hits 1.0 but MRR is 0.917.

Trade-off line: inspectability and cost (TF-IDF) versus paraphrase robustness (embeddings) versus extra moving parts (hybrids).

## 10. Conclusion (about 30 seconds)

On this corpus, dense retrieval is strictly better on both assigned metrics. The errors we can explain are vocabulary mismatch and generic shared terms. Hybrid is a reasonable insurance policy if you must keep a keyword engine; it is not, on this evidence, a better system than MiniLM alone.

---

## Possible instructor questions

**Q. Why only 12 queries?**
A. That is the labelled set in `queries.json` (assignment minimum is 10). We did not invent extra queries or relabel after seeing ranks. The cost is statistical: a single query is 8 percentage points of Hit Rate.

**Q. Is semantic search “cheating” because the dataset is small?**
A. Small collections can still expose TF-IDF failures (q02, q04). They cannot prove semantic search is always perfect. I would say the metric ceiling is a limitation of the experiment, not a proof of the model.

**Q. Did you tune α on the test queries?**
A. No. Headline α=0.5 and RRF c=60 are fixed. The sweep is labelled exploratory in `results/alpha_sensitivity.csv`.

**Q. Why not stem the TF-IDF baseline?**
A. Stemming would likely fix q04. The baseline was defined as sklearn’s default analyser so that stemming stays a separate ablation (`stemmed_tfidf_vectorizer`), not a silent change.

**Q. How is Hit Rate@3 different from precision@3?**
A. Hit Rate is binary per query: any relevant document in the top 3. Precision@3 would divide the number of relevant documents in the top 3 by 3, which penalises queries that have only one labelled document.

**Q. Why drop TF-IDF zeros instead of filling top-3 with arbitrary documents?**
A. A zero cosine is “no term overlap.” Ranking those ties by original document order would pretend d01 is a match for “qubit…”. Evaluation then uses the list the engine actually returns.

**Q. Why include the title in the indexed text?**
A. Several queries name the concept that also appears in the title. Both engines use the same `document_text` helper, so the comparison stays fair.

**Q. Could RRF hurt a good semantic ranking?**
A. In principle yes, if TF-IDF strongly ranks an unrelated document. It did not happen on these 12 queries. I would watch for that on a larger set.

**Q. Is cosine on MiniLM the same as a vector database?**
A. Same similarity, exhaustive over 32 documents. No ANN index is needed at this size.
