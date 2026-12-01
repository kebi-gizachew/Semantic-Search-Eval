"""Hit Rate@k and MRR@k must match the assignment definitions exactly."""

from src.evaluate import hit_and_rr, rank_of_doc, first_relevant_rank
import numpy as np


def test_hit_and_rr_rank_one():
    ranking = [("d01", 0.9), ("d02", 0.8), ("d03", 0.1)]
    out = hit_and_rr(ranking, ["d01"], k=3)
    assert out["hit"] == 1
    assert out["rr"] == 1.0
    assert out["first_rank"] == 1


def test_hit_and_rr_rank_two():
    ranking = [("d02", 0.9), ("d01", 0.8), ("d03", 0.1)]
    out = hit_and_rr(ranking, ["d01"], k=3)
    assert out["hit"] == 1
    assert out["rr"] == 0.5
    assert out["first_rank"] == 2


def test_hit_and_rr_rank_three():
    ranking = [("d02", 0.9), ("d03", 0.8), ("d01", 0.1)]
    out = hit_and_rr(ranking, ["d01"], k=3)
    assert out["hit"] == 1
    assert out["rr"] == 1.0 / 3.0
    assert out["first_rank"] == 3


def test_hit_and_rr_miss_outside_k():
    ranking = [("d02", 0.9), ("d03", 0.8), ("d04", 0.1), ("d01", 0.05)]
    out = hit_and_rr(ranking, ["d01"], k=3)
    assert out["hit"] == 0
    assert out["rr"] == 0.0
    assert out["first_rank"] is None


def test_hit_and_rr_uses_first_of_several_relevant():
    ranking = [("d09", 0.9), ("d08", 0.8), ("d01", 0.1)]
    out = hit_and_rr(ranking, ["d08", "d09"], k=3)
    assert out["hit"] == 1
    assert out["rr"] == 1.0
    assert out["first_rank"] == 1


def test_hit_and_rr_empty_ranking():
    out = hit_and_rr([], ["d01"], k=3)
    assert out["hit"] == 0
    assert out["rr"] == 0.0


def test_full_rank_helpers():
    scores = np.array([0.1, 0.9, 0.5])
    doc_ids = ["d01", "d02", "d03"]
    assert rank_of_doc(scores, doc_ids, "d02") == 1
    assert rank_of_doc(scores, doc_ids, "d03") == 2
    assert first_relevant_rank(scores, doc_ids, ["d01", "d03"]) == 2
