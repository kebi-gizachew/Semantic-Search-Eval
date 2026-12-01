"""Keyword search with sklearn TF-IDF and cosine similarity.

Baseline settings are fixed on purpose: lowercase + English stop words, no stemming.
Stemming is a separate experiment so we can measure that change on its own.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data import document_text


class TfidfSearch:
    def __init__(self, documents: list[dict], vectorizer: TfidfVectorizer | None = None):
        self.documents = documents
        self.doc_ids = [d["id"] for d in documents]
        self.doc_texts = [document_text(d) for d in documents]
        # Fixed baseline vectorizer unless a caller passes a different one (stemming).
        self.vectorizer = vectorizer or TfidfVectorizer(
            lowercase=True, stop_words="english"
        )
        self.doc_matrix = self.vectorizer.fit_transform(self.doc_texts)
        # Used later to show which query terms survived preprocessing.
        self.analyzer = self.vectorizer.build_analyzer()

    def score_all(self, query: str) -> np.ndarray:
        """Cosine similarity of the query against every document. Shape: (n_docs,)."""
        q_vec = self.vectorizer.transform([query])
        return cosine_similarity(q_vec, self.doc_matrix).ravel()

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        """Top-k documents, dropping scores of 0 because that means no shared terms."""
        scores = self.score_all(query)
        order = np.argsort(-scores, kind="stable")
        results: list[tuple[str, float]] = []
        for i in order:
            if scores[i] <= 0:
                # Remaining documents are also 0 or negative, so stop.
                break
            results.append((self.doc_ids[i], float(scores[i])))
            if len(results) >= k:
                break
        return results

    def analyze(self, text: str) -> list[str]:
        """Tokens the vectorizer actually uses after lowercasing and stop-word removal."""
        return self.analyzer(text)


def stemmed_tfidf_vectorizer():
    """Secondary experiment: same TF-IDF setup, but tokens are Porter-stemmed.

    sklearn ignores lowercase/stop_words when you pass a custom analyzer, so we
    reuse the default analyzer (which already lowercases and drops stop words)
    and then stem those tokens.
    """
    from nltk.stem import PorterStemmer

    stemmer = PorterStemmer()
    base = TfidfVectorizer(lowercase=True, stop_words="english")
    tokenize = base.build_analyzer()

    def analyzer(text: str):
        return [stemmer.stem(token) for token in tokenize(text)]

    return TfidfVectorizer(analyzer=analyzer)
