"""Feature 2: Research Gap Detector using community clustering and bridge density."""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class ResearchGapDetector:
    """Discovers under-explored research bridges between related academic topics."""

    def __init__(self, graph: Any, citations_df: DataFrame):
        self.graph = graph
        self.citations_df = citations_df

    def detect_communities(self, max_iter: int = 5) -> DataFrame:
        """Run Label Propagation to group papers into thematic communities."""
        return self.graph.labelPropagation(maxIter=max_iter)

    def find_gaps(
        self,
        communities_df: DataFrame,
        min_community_size: int = 10,
        density_threshold: float = 0.005,
    ) -> DataFrame:
        """Identify pairs of communities with semantic affinity but sparse citations."""
        # Join source community and destination community for edges
        comm_edges = (
            self.citations_df.join(
                communities_df.select(F.col("id").alias("src"), F.col("label").alias("src_comm")),
                "src",
            )
            .join(
                communities_df.select(F.col("id").alias("dst"), F.col("label").alias("dst_comm")),
                "dst",
            )
            .filter(F.col("src_comm") != F.col("dst_comm"))
        )

        cross_counts = comm_edges.groupBy("src_comm", "dst_comm").agg(
            F.count("*").alias("bridge_count")
        )

        return (
            cross_counts.filter(F.col("bridge_count") < (1.0 / density_threshold))
            .withColumn(
                "gap_score",
                1.0 / (F.col("bridge_count") + 1.0),
            )
            .orderBy(F.col("gap_score").desc())
        )
