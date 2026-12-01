"""TF-IDF and hybrid ranking behaviour, without loading a transformer."""

import numpy as np
import pytest

from src.hybrid import HybridSearch, reciprocal_rank_fusion, weighted_hybrid
from src.tfidf_search import TfidfSearch


class _FakeEngine:
    def __init__(self, doc_ids, scores):
        self.doc_ids = doc_ids
        self._scores = np.asarray(scores, dtype=float)

    def score_all(self, query: str):
        return self._scores


def _tiny_docs():
    return [
        {"id": "dA", "title": "Photosynthesis", "text": "chlorophyll light reactions glucose"},
        {"id": "dB", "title": "Batteries", "text": "lithium ion electric vehicles"},
        {"id": "dC", "title": "Unrelated", "text": "roman aqueducts gravity water"},
    ]


def test_tfidf_fits_on_documents_and_ranks_query():
    engine = TfidfSearch(_tiny_docs())
    ranking = engine.search("chlorophyll glucose", k=3)
    assert ranking[0][0] == "dA"
    assert ranking[0][1] > 0
    scores = engine.score_all("chlorophyll glucose")
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]


def test_tfidf_unknown_vocabulary_returns_empty():
    engine = TfidfSearch(_tiny_docs())
    ranking = engine.search("xyzzyplugh unknowntermzzz", k=3)
    assert ranking == []
    scores = engine.score_all("xyzzyplugh unknowntermzzz")
    assert np.allclose(scores, 0.0)


def test_tfidf_empty_query_returns_empty():
    engine = TfidfSearch(_tiny_docs())
    assert engine.search("", k=3) == []


def test_weighted_hybrid_alpha_extremes():
    semantic = np.array([1.0, 0.0, 0.5])
    tfidf = np.array([0.0, 1.0, 0.5])
    assert np.allclose(weighted_hybrid(semantic, tfidf, alpha=1.0), [1.0, 0.0, 0.5])
    assert np.allclose(weighted_hybrid(semantic, tfidf, alpha=0.0), [0.0, 1.0, 0.5])


def test_rrf_prefers_documents_ranked_high_by_both():
    semantic = np.array([0.9, 0.1, 0.8])
    tfidf = np.array([0.7, 0.0, 0.6])
    fused = reciprocal_rank_fusion(semantic, tfidf, c=60)
    assert fused.argmax() == 0
    assert fused[1] < fused[2]


def test_hybrid_search_interface_matches_baselines():
    docs = _tiny_docs()
    tfidf = TfidfSearch(docs)
    fake_sem = _FakeEngine(tfidf.doc_ids, [0.2, 0.9, 0.1])
    hybrid = HybridSearch(tfidf, fake_sem, method="weighted", alpha=0.5)
    ranking = hybrid.search("chlorophyll", k=2)
    assert len(ranking) == 2
    assert all(doc_id in tfidf.doc_ids for doc_id, _ in ranking)
    scores = hybrid.score_all("chlorophyll")
    assert scores.shape == (3,)


def test_hybrid_rejects_bad_parameters():
    docs = _tiny_docs()
    tfidf = TfidfSearch(docs)
    fake_sem = _FakeEngine(tfidf.doc_ids, [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        HybridSearch(tfidf, fake_sem, method="weighted", alpha=1.5)
    with pytest.raises(ValueError):
        HybridSearch(tfidf, fake_sem, method="rrf", c=0)
    with pytest.raises(ValueError):
        HybridSearch(tfidf, fake_sem, method="mystery")
