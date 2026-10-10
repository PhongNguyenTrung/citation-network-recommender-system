"""Evaluation metrics for recommender systems and ranking."""

import math
from collections.abc import Sequence


def compute_precision_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Calculate Precision@K: fraction of recommended items in top-K that are relevant."""
    if k <= 0 or not recommended:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return float(hits) / float(k)


def compute_recall_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Calculate Recall@K: fraction of relevant items captured in top-K."""
    if not relevant or k <= 0 or not recommended:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return float(hits) / float(len(relevant))


def compute_dcg_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Calculate Discounted Cumulative Gain at K with binary relevance."""
    dcg = 0.0
    top_k = recommended[:k]
    for i, item in enumerate(top_k):
        rel = 1.0 if item in relevant else 0.0
        dcg += rel / math.log2(i + 2.0)
    return dcg


def compute_ndcg_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Calculate Normalized Discounted Cumulative Gain (NDCG@K)."""
    if not relevant or k <= 0 or not recommended:
        return 0.0
    actual_dcg = compute_dcg_at_k(recommended, relevant, k)
    ideal_length = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(i + 2.0) for i in range(ideal_length))
    if idcg == 0.0:
        return 0.0
    return actual_dcg / idcg
