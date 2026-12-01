# Appendix

Supplementary tables from `python main.py`. Headline interpretation belongs in `reports/report.md`. Raw files live under `results/`.

## A. Dataset inventory

32 documents (`d01`–`d32`) covering biology, energy, climate, computing, history, and health. 12 queries:

| ID | Type | Query | Relevant |
| --- | --- | --- | --- |
| q01 | keyword | chlorophyll light reactions glucose | d01 |
| q02 | semantic | how do living cells turn food into usable energy | d02 |
| q03 | semantic | why do bacteria stop responding to medicine | d04 |
| q04 | keyword | qubit superposition entanglement | d29 |
| q05 | semantic | keeping a message private while sending it across the internet | d13 |
| q06 | multi_concept | solar and wind power feeding electricity into the grid | d06, d07 |
| q07 | keyword | Gutenberg movable type printing press | d20 |
| q08 | semantic | why are cities hotter than the countryside | d27 |
| q09 | semantic | how do insects help plants produce fruit | d31 |
| q10 | multi_concept | diet and sleep effects on brain health | d10, d11 |
| q11 | multi_concept | ocean acidification carbonate coral skeletons | d08, d09 |
| q12 | semantic | ancient engineers moving water to towns | d19 |

## B. Aggregate metrics (k = 3)

| system | n | Hit Rate@3 | MRR@3 | Δ Hit vs TF-IDF | Δ MRR vs TF-IDF |
| --- | ---: | ---: | ---: | ---: | ---: |
| tfidf | 12 | 0.8333 | 0.7778 | 0 | 0 |
| semantic | 12 | 1.0000 | 1.0000 | +0.1667 | +0.2222 |
| hybrid_weighted (α=0.5) | 12 | 1.0000 | 1.0000 | +0.1667 | +0.2222 |
| hybrid_rrf (c=60) | 12 | 1.0000 | 1.0000 | +0.1667 | +0.2222 |

## C. Metrics by query type

| system | type | n | Hit Rate@3 | MRR@3 |
| --- | --- | ---: | ---: | ---: |
| tfidf | keyword | 3 | 0.667 | 0.667 |
| tfidf | semantic | 6 | 0.833 | 0.722 |
| tfidf | multi_concept | 3 | 1.000 | 1.000 |
| semantic | keyword | 3 | 1.000 | 1.000 |
| semantic | semantic | 6 | 1.000 | 1.000 |
| semantic | multi_concept | 3 | 1.000 | 1.000 |
| hybrid_weighted | all three types | 3 / 6 / 3 | 1.000 | 1.000 |
| hybrid_rrf | all three types | 3 / 6 / 3 | 1.000 | 1.000 |

TF-IDF’s keyword Hit Rate@3 is 2/3 because q04 returns no documents. TF-IDF’s semantic MRR@3 is pulled down by q02 (0) and q12 (1/3).

## D. Per-query Hit and RR

| query | TF-IDF hit | TF-IDF RR | semantic hit | semantic RR | TF-IDF top-3 | semantic top-3 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| q01 | 1 | 1.000 | 1 | 1.000 | d01, d02, d30 | d01, d02, d06 |
| q02 | 0 | 0.000 | 1 | 1.000 | d23, d09, d01 | d02, d01, d18 |
| q03 | 1 | 1.000 | 1 | 1.000 | d04, d01 | d04, d03, d24 |
| q04 | 0 | 0.000 | 1 | 1.000 | _(empty)_ | d29, d10, d23 |
| q05 | 1 | 1.000 | 1 | 1.000 | d13, d28, d30 | d13, d30, d28 |
| q06 | 1 | 1.000 | 1 | 1.000 | d07, d06, d27 | d06, d07, d01 |
| q07 | 1 | 1.000 | 1 | 1.000 | d20, d23 | d20, d26, d29 |
| q08 | 1 | 1.000 | 1 | 1.000 | d27, d19, d28 | d27, d32, d28 |
| q09 | 1 | 1.000 | 1 | 1.000 | d31, d01, d21 | d31, d01, d02 |
| q10 | 1 | 1.000 | 1 | 1.000 | d10, d12, d25 | d10, d12, d11 |
| q11 | 1 | 1.000 | 1 | 1.000 | d08, d09, d22 | d08, d09, d01 |
| q12 | 1 | 0.333 | 1 | 1.000 | d07, d01, d19 | d19, d32, d18 |

q03 and q07 return fewer than three TF-IDF hits because remaining documents have score 0. Evaluation uses the list actually returned.

## E. Exploratory alpha sweep (not the primary comparison)

Weighted hybrid, same engines, α varied after the headline run.

| α | Hit Rate@3 | MRR@3 |
| ---: | ---: | ---: |
| 0.00 (TF-IDF only, after min-max) | 0.833 | 0.778 |
| 0.25 | 1.000 | 0.917 |
| 0.50 | 1.000 | 1.000 |
| 0.75 | 1.000 | 1.000 |
| 1.00 (semantic only, after min-max) | 1.000 | 1.000 |

Min-max scaling of a constant vector yields zeros, so α = 0 is not bit-identical to raw TF-IDF in general; on this run the aggregate metrics still match the TF-IDF baseline.

## F. Implementation notes

- Vectorizer fitted on documents only; queries use `transform`.
- Document embeddings computed once in `SemanticSearch.__init__`.
- Hybrid engines must share document order.
- Metrics: `src/evaluate.py` (`hit_and_rr`).
- Runner: `main.py`.
