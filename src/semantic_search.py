"""Dense retrieval with a sentence-transformer model.

Vectors are L2-normalised so cosine similarity is a plain dot product.
That is cheaper and numerically the same as cosine on unit vectors.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data import document_text

DEFAULT_MODEL = "all-MiniLM-L6-v2"


class SemanticSearch:
    def __init__(
        self,
        documents: list[dict],
        model_name: str = DEFAULT_MODEL,
        model: SentenceTransformer | None = None,
    ):
        self.documents = documents
        self.doc_ids = [d["id"] for d in documents]
        self.doc_texts = [document_text(d) for d in documents]
        self.model_name = model_name
        # CPU only, as required. encode() then stays on CPU.
        self.model = model or SentenceTransformer(model_name, device="cpu")
        self.doc_embeddings = self.model.encode(
            self.doc_texts, normalize_embeddings=True, show_progress_bar=False
        )

    def score_all(self, query: str) -> np.ndarray:
        """Cosine similarity vs every document (dot product of unit vectors)."""
        q = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        return (self.doc_embeddings @ q.T).ravel()

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        scores = self.score_all(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]
