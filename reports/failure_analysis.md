# Failure analysis

All ranks and scores below come from `python main.py` on the current `data/` files. TF-IDF scores are cosine similarities of TF-IDF vectors. Semantic scores are cosine similarities of L2-normalised `all-MiniLM-L6-v2` embeddings. TF-IDF omits documents with score 0 from the returned list.

## Case 1 — q02: paraphrase with only generic overlapping terms

| Field | Value |
| --- | --- |
| Query | how do living cells turn food into usable energy |
| Type | semantic |
| Information need | How cells extract usable energy (ATP) from food |
| Relevant | `d02` Cellular respiration |

**TF-IDF ranking (positive scores):** `d23` insulin/diabetes (0.151), `d09` coral reefs (0.145), `d01` photosynthesis (0.142). Labelled `d02` is **rank 4** (0.135). Hit Rate@3 = 0, RR@3 = 0.

**Semantic ranking:** `d02` (0.576), `d01` (0.516), `d18` hydrogen fuel cells (0.455). Hit Rate@3 = 1, RR@3 = 1.

**Why.** After English stop-word removal the query tokens are `living`, `cells`, `turn`, `food`, `usable`, `energy`. The respiration document talks about *cellular respiration*, *glucose*, and *ATP*. The surviving overlap is mainly *cells* and *energy*. Those tokens also appear in the diabetes passage (cells taking up glucose) and, with *food* / *energy*, in coral and photosynthesis. Inverse document frequency is not enough to put `d02` in the top three. The embedding model maps the paraphrase to the respiration passage anyway.

**What it demonstrates.** Term overlap can retrieve the right *topic family* (biology / energy) while still missing the labelled document at cut-off 3.

## Case 2 — q04: morphological mismatch, empty TF-IDF list

| Field | Value |
| --- | --- |
| Query | qubit superposition entanglement |
| Type | keyword (intended) |
| Information need | Quantum computing / qubits |
| Relevant | `d29` Quantum computing |

**TF-IDF ranking:** empty. No document has a positive score. In the full 32-document order of zeros, `d29` sits at **rank 29**. Hit Rate@3 = 0, RR@3 = 0.

**Semantic ranking:** `d29` (0.600), then weakly related documents with scores ≈ 0.12. Hit Rate@3 = 1, RR@3 = 1.

**Why.** Query tokens are exactly `qubit`, `superposition`, `entanglement`. The document uses *qubits*, *superpositions*, and *entangled*. The baseline vectorizer does not stem, so these are different vocabulary items. The query was designed as a keyword query; the surface forms still fail to match.

**What it demonstrates.** “Keyword” queries are not automatically safe for TF-IDF. Morphology and British/technical inflection can delete every matching term. Dense retrieval is robust here because those variants sit close in embedding space. Stemming would likely repair TF-IDF on this one query; that repair is a separate experiment (`stemmed_tfidf_vectorizer`) and is not mixed into the primary table.

## Case 3 — q12: Hit@3 succeeds, rank is poor

| Field | Value |
| --- | --- |
| Query | ancient engineers moving water to towns |
| Type | semantic |
| Information need | Historical gravity-fed water supply |
| Relevant | `d19` Roman aqueducts |

**TF-IDF ranking:** `d07` wind turbines (0.110), `d01` photosynthesis (0.059), `d19` (0.056). First relevant rank = **3**. Hit Rate@3 = 1, RR@3 = \(1/3\).

**Semantic ranking:** `d19` (0.550), `d32` soil erosion (0.234), `d18` (0.156). RR@3 = 1.

**Why.** Query tokens: `ancient`, `engineers`, `moving`, `water`, `towns`. The aqueducts passage contains *water* (and *cities*, not *towns*) but not *ancient* or *engineers*. Wind turbines match *moving* (“moving air”). Photosynthesis mentions water as a reactant. A single common token is enough for a weak hit, not for rank 1.

**What it demonstrates.** Hit Rate@3 can hide a bad ranking. MRR@3 records that the labelled document was only the third result.

## Cases that did not occur

- No query had semantic Hit@3 = 0 and TF-IDF Hit@3 = 1.
- No query had both systems missing the labelled document in the top three.

On this labelled set, every semantic failure we might have studied is absent. The interesting contrast is entirely on the TF-IDF side.

## Hybrid behaviour on these queries

For q02, q04, and q12, both the weighted hybrid (\(\alpha = 0.5\)) and RRF place a labelled document at rank 1, matching semantic search. Hybrid fusion therefore repairs TF-IDF on these cases; it does not create a new error of its own in this run.
