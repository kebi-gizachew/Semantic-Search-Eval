# Information Retrieval: TF-IDF vs Semantic Search

## 1. Introduction

Keyword search and semantic search answer the same question—which documents match this query?—with different notions of match. TF-IDF rewards overlapping terms after stop-word removal. A sentence transformer encodes meaning, so a query can retrieve a relevant document even when they share few or no tokens.

This project compares those two baselines on a small, self-authored labelled corpus, then tests two hybrid combiners on the **same** documents, queries, and relevance labels. The evaluation cut-off is three documents, matching a typical “first screen” of results. The goal is not to claim a universal ranking of methods, but to measure what each method actually does on this collection and to explain the failures with evidence.

## 2. Dataset and Queries

The collection is original course material, stored in `data/documents.json` and `data/queries.json`. It is not an external benchmark (TREC, MS MARCO, etc.).

| Item | Size |
| --- | ---: |
| Documents | 32 |
| Queries | 12 |
| Mean relevant documents per query | 1.25 |

Each document has an `id`, a `title`, and a short passage. Both engines index `title` plus `text`. Queries are labelled with one of three types:

- **keyword** (3): distinctive terms that appear, or were expected to appear, in the target document.
- **semantic** (6): paraphrases of the information need, with little obligatory term overlap.
- **multi_concept** (3): two related documents are labelled relevant (for example solar *and* wind generation).

Relevance is binary and query-specific. Labels were not adjusted after seeing rankings.

## 3. Methodology

**TF-IDF.** A `TfidfVectorizer` (lowercase, English stop words, no stemming) is fitted on documents only. Each query is transformed with that vocabulary. Cosine similarity produces a score for every document. A score of 0 means no shared terms; those documents are omitted from the returned list.

**Semantic search.** The CPU model `all-MiniLM-L6-v2` encodes each document once. Embeddings are L2-normalised. The query is encoded the same way. Cosine similarity is the dot product of unit vectors. Every document receives a score, so the method always returns three results.

**Weighted hybrid.** Per query, both score vectors are min-max scaled to `[0, 1]` and combined as \(\alpha s_{\text{sem}} + (1-\alpha) s_{\text{tfidf}}\). The primary comparison uses \(\alpha = 0.5\), chosen in advance, not fitted on these 12 queries. An alpha sweep is reported only as a sensitivity check.

**Reciprocal Rank Fusion.** Each system contributes \(1/(c + \text{rank})\) with \(c = 60\). Semantic search ranks every document. TF-IDF contributes only for documents with a positive score, so a zero-overlap document is not given a fake keyword rank.

## 4. Evaluation Metrics

Both metrics look only at the top three returned documents.

**Hit Rate@3** is 1 if at least one labelled document appears in that list, otherwise 0. The reported figure is the mean over queries.

**MRR@3** is the reciprocal of the rank of the *first* labelled document: 1, \(1/2\), or \(1/3\). If none of the top three is labelled, the score is 0. Extra relevant documents after the first do not increase the score.

All four systems are scored with these definitions on the same 12 queries.

## 5. Experimental Results

| Method | Hit Rate@3 | MRR@3 |
| --- | ---: | ---: |
| TF-IDF | 0.833 | 0.778 |
| Semantic (`all-MiniLM-L6-v2`) | **1.000** | **1.000** |
| Weighted hybrid (\(\alpha=0.5\)) | 1.000 | 1.000 |
| RRF (\(c=60\)) | 1.000 | 1.000 |

TF-IDF answers 10 of 12 queries within three documents. Its two misses, and one weak hit at rank 3, pull MRR@3 down to 0.778. Semantic search places a labelled document at rank 1 for every query.

By query type, TF-IDF is weakest on the keyword set (Hit Rate@3 = 0.667) because one “keyword” query has **no** vocabulary overlap after tokenisation (see §6, q04). Multi-concept queries, which reuse distinctive terms such as *ocean acidification* and *coral*, are perfect for both baselines.

These numbers describe this 12-query collection. Semantic search hitting the metric ceiling means we cannot measure how often it would fail on a harder or larger set.

## 6. Failure Analysis

Three cases from the actual rankings (full evidence in `reports/failure_analysis.md`):

1. **q02** — “how do living cells turn food into usable energy.” Need: cellular respiration (`d02`). TF-IDF ranks insulin/diabetes, coral reefs, then photosynthesis; `d02` is **rank 4** (Hit@3 = 0). The only surviving overlapping tokens are *cells* and *energy*, which several biology documents share. Semantic search ranks `d02` first (cosine 0.576).

2. **q04** — “qubit superposition entanglement.” Need: quantum computing (`d29`). The document uses *qubits*, *superpositions*, and *entangled*. Without stemming, TF-IDF has **zero** overlapping terms and returns an empty list. Semantic search still ranks `d29` first (cosine 0.600). This is a morphology / vocabulary-mismatch failure, not a “semantics versus keywords” story in the usual sense.

3. **q12** — “ancient engineers moving water to towns.” Need: Roman aqueducts (`d19`). TF-IDF Hit@3 succeeds, but only at **rank 3** (RR = \(1/3\)). The sole overlapping content word is *water*; wind turbines win on *moving*. Semantic search ranks `d19` first (cosine 0.550).

No query in this run is a semantic miss that TF-IDF repairs.

## 7. Improvement and Trade-offs

At \(\alpha = 0.5\), the weighted hybrid and RRF both match semantic search: Hit Rate@3 = 1.000, MRR@3 = 1.000. They recover the two TF-IDF misses, so they improve **on TF-IDF**. They do **not** improve on semantic search, because semantic search already has a labelled document at rank 1 everywhere.

The exploratory alpha sweep is consistent with that picture: \(\alpha = 0\) reproduces TF-IDF; \(\alpha \ge 0.5\) matches the semantic ceiling on this set. \(\alpha = 0.25\) reaches Hit Rate@3 = 1.000 but MRR@3 = 0.917, so a light semantic mix can still leave a relevant document below rank 1.

Trade-offs that remain even when metrics tie:

- TF-IDF is transparent (inspectable tokens) and cheap; it fails when terms do not match exactly.
- Semantic search handles paraphrase and morphology; it needs a model download and produces less inspectable scores.
- Hybrids add combination rules and a scaling step. On this collection they mainly act as a safety net for TF-IDF, not as a better ranker than the dense baseline.

Stemming is implemented as an optional TF-IDF variant (`stemmed_tfidf_vectorizer`) but is not part of the primary table, so it is not used to claim a headline improvement.

## 8. Conclusion

On this 32-document, 12-query corpus, dense retrieval with `all-MiniLM-L6-v2` dominates TF-IDF on Hit Rate@3 (1.000 vs 0.833) and MRR@3 (1.000 vs 0.778). The TF-IDF errors are concrete: shared generic tokens outranking the labelled passage, a morphological mismatch that yields no keyword hits, and a paraphrase whose only overlapping word is too common. Hybrid fusion matches the semantic baseline here; it should be described as closing TF-IDF’s gaps, not as a demonstrated upgrade over embeddings. A larger, more adversarial query set would be required before claiming that either hybrid generalises.
