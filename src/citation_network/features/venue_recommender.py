"""Feature 5: Venue Recommender for researchers submitting new papers."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class VenueRecommender:
    """Recommends target publication venues (conferences/journals) given reference lists and keywords."""

    def __init__(self, papers_df: DataFrame, pagerank_df: DataFrame):
        self.papers_df = papers_df
        self.pagerank_df = pagerank_df

    def recommend_by_references(
        self,
        reference_paper_ids: list[str],
        top_k: int = 5,
    ) -> DataFrame:
        """Aggregate venues of referenced papers weighted by venue prestige (PageRank)."""
        ref_df = self.papers_df.filter(F.col("id").isin(reference_paper_ids))

        scored_venues = (
            ref_df.join(self.pagerank_df, "id", "left")
            .na.fill({"global_pagerank": 1.0})
            .groupBy("venue")
            .agg(
                F.count("*").alias("ref_count"),
                F.avg("global_pagerank").alias("prestige_score"),
            )
            .filter(F.col("venue") != "Unknown")
            .withColumn(
                "venue_score",
                (0.6 * F.col("ref_count")) + (0.4 * F.col("prestige_score")),
            )
            .orderBy(F.col("venue_score").desc())
            .limit(top_k)
        )

        return scored_venues
