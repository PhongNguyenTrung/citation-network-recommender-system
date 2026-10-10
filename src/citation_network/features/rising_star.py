"""Feature 3: Rising Star Predictor for recent papers with high momentum and authority."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class RisingStarPredictor:
    """Predicts high-impact breakthrough papers published within recent years."""

    def __init__(self, papers_df: DataFrame, citations_df: DataFrame, pagerank_df: DataFrame):
        self.papers_df = papers_df
        self.citations_df = citations_df
        self.pagerank_df = pagerank_df

    def predict(
        self,
        year_from: int = 2021,
        top_k: int = 20,
    ) -> DataFrame:
        """Score papers based on Authority Score (sum of citing papers' PageRank) and citation velocity."""
        # Calculate authority: papers that cite paper X pass their PageRank to X
        # citations: src cites dst. So dst receives authority from src's PageRank
        citing_authority = (
            self.citations_df.join(
                self.pagerank_df.select(
                    F.col("id").alias("src"), F.col("global_pagerank").alias("citing_pr")
                ),
                "src",
            )
            .groupBy("dst")
            .agg(F.sum("citing_pr").alias("authority_score"))
            .withColumnRenamed("dst", "id")
        )

        recent_papers = self.papers_df.filter(F.col("year") >= year_from)

        scored = (
            recent_papers.join(citing_authority, "id", "left")
            .na.fill({"authority_score": 0.0})
            .withColumn(
                "velocity",
                F.col("n_citation") / (2026 - F.col("year") + 1),
            )
            .withColumn(
                "rising_score",
                (0.6 * F.col("authority_score")) + (0.4 * F.log1p(F.col("velocity"))),
            )
        )

        return (
            scored.select("id", "title", "venue", "year", "n_citation", "rising_score")
            .orderBy(F.col("rising_score").desc())
            .limit(top_k)
        )
