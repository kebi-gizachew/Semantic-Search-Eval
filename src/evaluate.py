"""Hit Rate@3 and MRR@3, plus helpers for full-ranking failure analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def hit_and_rr(ranking: list[tuple[str, float]], relevant: list[str], k: int = 3) -> dict:
    """Look only at the top-k returned documents.

    Hit = 1 if at least one labelled document appears in that list.
    Reciprocal rank = 1/rank of the first labelled document, otherwise 0.
    """
    top = ranking[:k]
    relevant_set = set(relevant)
    first_rank = None
    for i, (doc_id, _score) in enumerate(top, start=1):
        if doc_id in relevant_set:
            first_rank = i
            break
    return {
        "hit": int(first_rank is not None),
        "rr": (1.0 / first_rank) if first_rank is not None else 0.0,
        "first_rank": first_rank,
        "top_ids": [doc_id for doc_id, _ in top],
        "top_scores": [float(score) for _, score in top],
    }


def rank_of_doc(scores: np.ndarray, doc_ids: list[str], doc_id: str) -> int:
    """1-based rank of one document in the full score vector (1 = best)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranked_ids = [doc_ids[i] for i in order]
    return ranked_ids.index(doc_id) + 1


def first_relevant_rank(scores: np.ndarray, doc_ids: list[str], relevant: list[str]) -> int:
    """Rank of the best-placed labelled document in the full list."""
    return min(rank_of_doc(scores, doc_ids, r) for r in relevant)


def evaluate_engine(engine, queries: list[dict], k: int = 3, system_name: str = "") -> pd.DataFrame:
    rows = []
    for q in queries:
        ranking = engine.search(q["query"], k=k)
        metrics = hit_and_rr(ranking, q["relevant"], k=k)
        scores = engine.score_all(q["query"])
        rows.append(
            {
                "query_id": q["id"],
                "type": q["type"],
                "query": q["query"],
                "relevant": "|".join(q["relevant"]),
                "system": system_name or getattr(engine, "model_name", engine.__class__.__name__),
                "hit": metrics["hit"],
                "rr": metrics["rr"],
                "first_rank_in_topk": (
                    metrics["first_rank"] if metrics["first_rank"] is not None else np.nan
                ),
                "top_ids": "|".join(metrics["top_ids"]),
                "top_scores": "|".join(f"{s:.6f}" for s in metrics["top_scores"]),
                "best_relevant_full_rank": first_relevant_rank(
                    scores, engine.doc_ids, q["relevant"]
                ),
            }
        )
    return pd.DataFrame(rows)


def summarise(per_query: pd.DataFrame) -> pd.DataFrame:
    """One row per system: mean hit rate and mean reciprocal rank."""
    rows = []
    for system, group in per_query.groupby("system", sort=False):
        rows.append(
            {
                "system": system,
                "n_queries": int(len(group)),
                "hit_rate_at_3": float(group["hit"].mean()),
                "mrr_at_3": float(group["rr"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarise_by_type(per_query: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, qtype), group in per_query.groupby(["system", "type"], sort=False):
        rows.append(
            {
                "system": system,
                "type": qtype,
                "n_queries": int(len(group)),
                "hit_rate_at_3": float(group["hit"].mean()),
                "mrr_at_3": float(group["rr"].mean()),
            }
        )
    return pd.DataFrame(rows)


def wide_baseline(per_query: pd.DataFrame, tfidf_name: str, semantic_name: str) -> pd.DataFrame:
    """One row per query with both baseline systems side by side."""
    tfidf = per_query[per_query["system"] == tfidf_name].set_index("query_id")
    sem = per_query[per_query["system"] == semantic_name].set_index("query_id")
    out = pd.DataFrame(
        {
            "query_id": tfidf.index,
            "type": tfidf["type"].values,
            "query": tfidf["query"].values,
            "relevant": tfidf["relevant"].values,
            "tfidf_hit": tfidf["hit"].values,
            "tfidf_rr": tfidf["rr"].values,
            "tfidf_top3": tfidf["top_ids"].values,
            "tfidf_best_relevant_rank": tfidf["best_relevant_full_rank"].values,
            "semantic_hit": sem["hit"].values,
            "semantic_rr": sem["rr"].values,
            "semantic_top3": sem["top_ids"].values,
            "semantic_best_relevant_rank": sem["best_relevant_full_rank"].values,
        }
    )
    return out.reset_index(drop=True)
