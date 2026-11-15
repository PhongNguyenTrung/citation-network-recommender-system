"""Hybrid ranker combining Collaborative Filtering, Graph Centrality, and Recency."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class HybridRanker:
    """Computes final multi-factor recommendation score.

    Score = alpha * norm(als_score) + beta * norm(ppr_score) + gamma * recency_boost
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.3,
        gamma: float = 0.2,
        base_year: int = 2020,
        max_year: int = 2026,
        normalize: bool = True,
    ):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.base_year = base_year
        self.max_year = max(max_year, base_year + 1)
        self.normalize = normalize

    def rank(
        self,
        candidates_df: DataFrame,
        ppr_df: DataFrame,
        papers_meta_df: DataFrame,
        top_k: int = 10,
    ) -> DataFrame:
        """Join candidate recommendations with graph scores and paper metadata."""
        joined = (
            candidates_df.join(
                ppr_df, "id", "outer" if "als_score" in candidates_df.columns else "left"
            )
            .join(papers_meta_df, "id", "inner")
            .na.fill({"als_score": 0.0, "ppr_score": 0.0, "year": self.base_year})
        )

        span = float(self.max_year - self.base_year)
        scored = joined.withColumn(
            "recency_boost",
            F.when(
                F.col("year") >= self.base_year,
                F.least(F.lit(1.0), (F.col("year") - self.base_year) / span),
            ).otherwise(0.0),
        )

        if self.normalize:
            stats = scored.agg(
                F.max("als_score").alias("max_als"),
                F.max("ppr_score").alias("max_ppr"),
            ).first()
            max_als = (
                float(stats["max_als"])
                if stats and stats["max_als"] and stats["max_als"] > 0
                else 1.0
            )
            max_ppr = (
                float(stats["max_ppr"])
                if stats and stats["max_ppr"] and stats["max_ppr"] > 0
                else 1.0
            )
            als_term = F.greatest(F.lit(0.0), F.col("als_score") / F.lit(max_als))
            ppr_term = F.greatest(F.lit(0.0), F.col("ppr_score") / F.lit(max_ppr))
        else:
            als_term = F.col("als_score")
            ppr_term = F.col("ppr_score")

        scored = scored.withColumn(
            "final_score",
            (self.alpha * als_term)
            + (self.beta * ppr_term)
            + (self.gamma * F.col("recency_boost")),
        )

        return (
            scored.select("id", "title", "venue", "year", "final_score", "als_score", "ppr_score")
            .orderBy(F.col("final_score").desc())
            .limit(top_k)
        )
