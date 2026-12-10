"""Unit tests for recommender evaluation metrics."""

import pytest

from citation_network.utils.metrics import (
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_rankings,
)


def test_precision_at_k():
    recommended = ["p1", "p2", "p3", "p4", "p5"]
    relevant = {"p1", "p3", "p7"}

    # Top-2: ["p1", "p2"] -> 1 hit out of 2 -> 0.5
    assert compute_precision_at_k(recommended, relevant, 2) == 0.5

    # Top-5: ["p1", "p2", "p3", "p4", "p5"] -> 2 hits out of 5 -> 0.4
    assert compute_precision_at_k(recommended, relevant, 5) == 0.4

    # Top-0 or empty
    assert compute_precision_at_k(recommended, relevant, 0) == 0.0
    assert compute_precision_at_k([], relevant, 5) == 0.0


def test_recall_at_k():
    recommended = ["p1", "p2", "p3", "p4", "p5"]
    relevant = {"p1", "p3", "p7", "p8"}  # 4 relevant items

    # Top-2: ["p1", "p2"] -> 1 hit out of 4 -> 0.25
    assert compute_recall_at_k(recommended, relevant, 2) == 0.25

    # Top-5: ["p1", "p2", "p3", "p4", "p5"] -> 2 hits out of 4 -> 0.5
    assert compute_recall_at_k(recommended, relevant, 5) == 0.5

    # Empty
    assert compute_recall_at_k([], relevant, 5) == 0.0
    assert compute_recall_at_k(recommended, set(), 5) == 0.0


def test_ndcg_at_k():
    recommended = ["p1", "p2", "p3"]
    # Perfect ranking: all top items are relevant
    relevant_perfect = {"p1", "p2", "p3"}
    assert pytest.approx(compute_ndcg_at_k(recommended, relevant_perfect, 3), 0.001) == 1.0

    # No hits
    relevant_none = {"p9", "p10"}
    assert compute_ndcg_at_k(recommended, relevant_none, 3) == 0.0

    # Partial hit
    relevant_partial = {"p2"}
    ndcg = compute_ndcg_at_k(recommended, relevant_partial, 3)
    assert 0.0 < ndcg < 1.0


def test_evaluate_rankings():
    recs = {
        "u1": ["p1", "p2", "p3"],
        "u2": ["p4", "p5", "p6"],
    }
    gt = {
        "u1": {"p1", "p3"},
        "u2": {"p9"},
    }
    metrics = evaluate_rankings(recs, gt, k=3)
    assert metrics["num_users"] == 2.0
    assert pytest.approx(metrics["precision@3"], 1e-4) == (2.0 / 3.0 + 0.0) / 2.0
    assert pytest.approx(metrics["recall@3"], 1e-4) == (1.0 + 0.0) / 2.0
    assert pytest.approx(metrics["hit_rate@3"], 1e-4) == 0.5
    assert evaluate_rankings({}, {}, k=3)["num_users"] == 0.0
