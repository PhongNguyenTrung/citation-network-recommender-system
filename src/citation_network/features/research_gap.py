"""Feature 2: Research Gap Detector using community clustering and bridge density."""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from citation_network.graph.community import CommunityDetector


class ResearchGapDetector:
    """Discovers under-explored research bridges between related academic topics."""

    def __init__(
        self,
        graph: Any,
        citations_df: DataFrame,
        papers_df: DataFrame | None = None,
    ):
        self.graph = graph
        self.citations_df = citations_df
        self.papers_df = papers_df

    def detect_communities(self, max_iter: int = 5) -> DataFrame:
        """Run Label Propagation to group papers into thematic communities."""
        detector = CommunityDetector(
            graph=self.graph,
            vertices_df=self.papers_df,
            edges_df=self.citations_df,
        )
        return detector.detect_communities(max_iter=max_iter)

    def find_gaps(
        self,
        communities_df: DataFrame,
        min_community_size: int = 10,
        density_threshold: float = 0.005,
    ) -> DataFrame:
        """Identify pairs of communities with semantic affinity but sparse citations."""
        comm_col = "community" if "community" in communities_df.columns else "label"
        normalized_comm = communities_df.select(
            F.col("id"), F.col(comm_col).alias("community")
        )

        if self.papers_df is not None and "fos" in self.papers_df.columns:
            return CommunityDetector.find_research_gaps(
                communities_df=normalized_comm,
                edges_df=self.citations_df,
                papers_df=self.papers_df,
                min_community_size=min_community_size,
            )

        comm_edges = (
            self.citations_df.join(
                normalized_comm.select(
                    F.col("id").alias("src"), F.col("community").alias("src_comm")
                ),
                "src",
            )
            .join(
                normalized_comm.select(
                    F.col("id").alias("dst"), F.col("community").alias("dst_comm")
                ),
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
