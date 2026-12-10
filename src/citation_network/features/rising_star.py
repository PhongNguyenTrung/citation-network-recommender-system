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
        year_from: int | None = None,
        top_k: int = 20,
        reference_year: int | None = None,
    ) -> DataFrame:
        """Score recent papers using normalized PageRank authority and citation velocity."""
        if reference_year is None:
            max_year_row = self.papers_df.agg(F.max("year").alias("max_year")).first()
            reference_year = (
                int(max_year_row["max_year"])
                if max_year_row and max_year_row["max_year"] is not None
                else 2020
            )
        if year_from is None:
            year_from = reference_year - 5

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

        recent_papers = self.papers_df.filter(
            F.col("year").isNotNull() & (F.col("year") >= year_from)
        )

        with_raw = (
            recent_papers.join(citing_authority, "id", "left")
            .na.fill({"authority_score": 0.0, "n_citation": 0})
            .withColumn(
                "velocity",
                F.col("n_citation")
                / F.greatest(F.lit(1), F.lit(reference_year) - F.col("year") + 1),
            )
            .withColumn("log_velocity", F.log1p(F.col("velocity")))
        )

        bounds = with_raw.agg(
            F.max("authority_score").alias("max_auth"),
            F.max("log_velocity").alias("max_vel"),
        ).first()
        max_auth = float(bounds["max_auth"]) if bounds and bounds["max_auth"] else 0.0
        max_vel = float(bounds["max_vel"]) if bounds and bounds["max_vel"] else 0.0

        auth_norm = F.col("authority_score") / F.lit(max_auth) if max_auth > 0 else F.lit(0.0)
        vel_norm = F.col("log_velocity") / F.lit(max_vel) if max_vel > 0 else F.lit(0.0)

        scored = with_raw.withColumn(
            "rising_score",
            (F.lit(0.6) * auth_norm) + (F.lit(0.4) * vel_norm),
        )

        return (
            scored.select("id", "title", "venue", "year", "n_citation", "rising_score")
            .orderBy(F.col("rising_score").desc())
            .limit(top_k)
        )
