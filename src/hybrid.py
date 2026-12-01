"""Combine TF-IDF and semantic scores.

Two fixed methods are used for headline numbers:
- weighted sum after min-max scaling, alpha=0.5
- Reciprocal Rank Fusion (RRF) with c=60

Alpha is not chosen on the 24 test queries. The sweep is a sensitivity chart only.
"""

from __future__ import annotations

import numpy as np


def minmax(scores: np.ndarray) -> np.ndarray:
    """Scale a score vector to [0, 1] for this query.

    Raw TF-IDF cosine and embedding cosine live on different ranges, so adding
    them without scaling lets the larger-range system dominate. If every score
    is the same, the range is zero and we return zeros (no information).
    """
    scores = np.asarray(scores, dtype=float)
    lo = scores.min()
    hi = scores.max()
    if hi - lo == 0:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def weighted_hybrid(
    semantic_scores: np.ndarray, tfidf_scores: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    """alpha * scaled semantic + (1 - alpha) * scaled TF-IDF.

    alpha=1.0 is pure semantic; alpha=0.0 is pure TF-IDF (after min-max).
    """
    return alpha * minmax(semantic_scores) + (1.0 - alpha) * minmax(tfidf_scores)


def _ranks_from_scores(scores: np.ndarray, mask: np.ndarray | None = None) -> dict[int, int]:
    """1-based ranks for documents we keep. Higher score = better (rank 1).

    numpy.argsort is stable, so ties keep the original document order.
    """
    scores = np.asarray(scores, dtype=float)
    if mask is None:
        indices = np.arange(len(scores))
    else:
        indices = np.flatnonzero(mask)
    # Sort the kept indices by score, highest first.
    order = indices[np.argsort(-scores[indices], kind="stable")]
    return {int(doc_i): rank for rank, doc_i in enumerate(order, start=1)}


def reciprocal_rank_fusion(
    semantic_scores: np.ndarray, tfidf_scores: np.ndarray, c: int = 60
) -> np.ndarray:
    """RRF: sum 1/(c + rank) over systems that retrieved the document.

    Semantic always contributes (every document has a rank).
    TF-IDF contributes only when score > 0. A zero-score document is not a
    real keyword match; giving it a rank would invent a tie order.
    """
    n = len(semantic_scores)
    fused = np.zeros(n, dtype=float)

    for _doc_i, rank in _ranks_from_scores(semantic_scores).items():
        fused[_doc_i] += 1.0 / (c + rank)

    tfidf_ranks = _ranks_from_scores(tfidf_scores, mask=np.asarray(tfidf_scores) > 0)
    for doc_i, rank in tfidf_ranks.items():
        fused[doc_i] += 1.0 / (c + rank)

    return fused


class HybridSearch:
    def __init__(self, tfidf_engine, semantic_engine, method: str = "weighted", alpha: float = 0.5, c: int = 60):
        if tfidf_engine.doc_ids != semantic_engine.doc_ids:
            raise ValueError("Hybrid engines must share the same document order")
        if method not in ("weighted", "rrf"):
            raise ValueError(f"Unknown hybrid method: {method}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if c < 1:
            raise ValueError("RRF constant c must be >= 1")
        self.tfidf = tfidf_engine
        self.semantic = semantic_engine
        self.doc_ids = tfidf_engine.doc_ids
        self.method = method
        self.alpha = alpha
        self.c = c

    def score_all(self, query: str) -> np.ndarray:
        sem = self.semantic.score_all(query)
        tfidf = self.tfidf.score_all(query)
        if self.method == "weighted":
            return weighted_hybrid(sem, tfidf, alpha=self.alpha)
        if self.method == "rrf":
            return reciprocal_rank_fusion(sem, tfidf, c=self.c)
        raise ValueError(f"Unknown hybrid method: {self.method}")

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        scores = self.score_all(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]
