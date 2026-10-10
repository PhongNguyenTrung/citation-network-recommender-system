"""Hybrid ranker combining Collaborative Filtering, Graph Centrality, and Recency."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class HybridRanker:
    """Computes final multi-factor recommendation score.

    Score = alpha * als_score + beta * ppr_score + gamma * recency_boost
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.3,
        gamma: float = 0.2,
        base_year: int = 2020,
    ):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.base_year = base_year

    def rank(
        self,
        candidates_df: DataFrame,
        ppr_df: DataFrame,
        papers_meta_df: DataFrame,
        top_k: int = 10,
    ) -> DataFrame:
        """Join candidate recommendations with graph scores and paper metadata."""
        joined = (
            candidates_df.join(ppr_df, "id", "left")
            .join(papers_meta_df, "id", "left")
            .na.fill({"als_score": 0.0, "ppr_score": 0.0, "year": self.base_year})
        )

        scored = joined.withColumn(
            "recency_boost",
            F.when(
                F.col("year") >= self.base_year,
                (F.col("year") - self.base_year) / 5.0,
            ).otherwise(0.0),
        ).withColumn(
            "final_score",
            (self.alpha * F.col("als_score"))
            + (self.beta * F.col("ppr_score"))
            + (self.gamma * F.col("recency_boost")),
        )

        return (
            scored.select("id", "title", "venue", "year", "final_score", "als_score", "ppr_score")
            .orderBy(F.col("final_score").desc())
            .limit(top_k)
        )
