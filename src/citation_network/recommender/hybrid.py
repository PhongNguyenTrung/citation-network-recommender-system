"""Hybrid ranker combining Collaborative Filtering, Graph Centrality, and Recency."""

import pyspark.sql.functions as F
from pyspark.sql import Column, DataFrame


class HybridRanker:
    """Computes final multi-factor recommendation score.

    Score = alpha * norm(als_score) + beta * norm(ppr_score) + gamma * recency_boost
    """

    def __init__(
        self,
        alpha: float = 0.70,
        beta: float = 0.30,
        gamma: float = 0.00,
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
        """Join candidate recommendations with graph scores and paper metadata.

        A paper without an ALS (or PPR) score gets the lowest normalized term, 0, rather
        than a filled raw 0.0: implicit-ALS dot products can be negative, so a raw 0.0 would
        rank a paper the model never scored above papers it scored low. A paper without a
        publication year gets no recency boost and keeps a null year.
        """
        has_als = "als_score" in candidates_df.columns
        joined = candidates_df.join(ppr_df, "id", "outer" if has_als else "left").join(
            papers_meta_df, "id", "inner"
        )
        if not has_als:
            joined = joined.withColumn("als_score", F.lit(None).cast("double"))
        if "ppr_score" not in joined.columns:
            joined = joined.withColumn("ppr_score", F.lit(None).cast("double"))

        span = float(self.max_year - self.base_year)
        scored = joined.withColumn(
            "recency_boost",
            F.when(
                F.col("year") >= self.base_year,
                F.least(F.lit(1.0), (F.col("year") - self.base_year) / span),
            ).otherwise(0.0),
        )

        if self.normalize:
            # Min and max over the scores that exist; aggregates skip nulls
            stats = scored.agg(
                F.min("als_score").alias("min_als"),
                F.max("als_score").alias("max_als"),
                F.min("ppr_score").alias("min_ppr"),
                F.max("ppr_score").alias("max_ppr"),
            ).first()
            als_term = self._min_max(
                "als_score",
                stats["min_als"] if stats else None,
                stats["max_als"] if stats else None,
            )
            ppr_term = self._min_max(
                "ppr_score",
                stats["min_ppr"] if stats else None,
                stats["max_ppr"] if stats else None,
            )
        else:
            als_term = F.coalesce(F.col("als_score"), F.lit(0.0))
            ppr_term = F.coalesce(F.col("ppr_score"), F.lit(0.0))

        scored = scored.withColumn(
            "final_score",
            (self.alpha * als_term)
            + (self.beta * ppr_term)
            + (self.gamma * F.col("recency_boost")),
        )

        return (
            scored.select(
                "id",
                "title",
                "venue",
                "year",
                "final_score",
                F.coalesce(F.col("als_score"), F.lit(0.0)).alias("als_score"),
                F.coalesce(F.col("ppr_score"), F.lit(0.0)).alias("ppr_score"),
            )
            .orderBy(F.col("final_score").desc())
            .limit(top_k)
        )

    @staticmethod
    def _min_max(col_name: str, lo: float | None, hi: float | None) -> Column:
        """Scales a score column to [0, 1]; a missing score, or a constant column, maps to 0."""
        if lo is None or hi is None or float(hi) <= float(lo):
            return F.lit(0.0)
        scaled = (F.col(col_name) - F.lit(float(lo))) / F.lit(float(hi) - float(lo))
        return F.coalesce(scaled, F.lit(0.0))
