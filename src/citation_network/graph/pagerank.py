"""PageRank analytics: Global influence and Personalized PageRank."""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class PageRankAnalyzer:
    """Executes Global PageRank and Personalized PageRank on citation graphs."""

    def __init__(self, graph: Any, reset_prob: float = 0.15, tol: float = 0.01):
        self.graph = graph
        self.reset_prob = reset_prob
        self.tol = tol

    def run_global_pagerank(self, max_iter: int = 20) -> DataFrame:
        """Computes global PageRank score for each paper node."""
        results = self.graph.pageRank(
            resetProbability=self.reset_prob,
            tol=self.tol,
            maxIter=max_iter,
        )
        return results.vertices.select(
            F.col("id"),
            F.col("pagerank").alias("global_pagerank"),
        )

    def run_personalized_pagerank(
        self,
        seed_paper_ids: list[str],
        max_iter: int = 15,
    ) -> DataFrame:
        """Personalized PageRank biased towards seed papers user has read/cited."""
        if not seed_paper_ids:
            return self.run_global_pagerank(max_iter=max_iter).withColumnRenamed(
                "global_pagerank", "ppr_score"
            )

        # GraphFrames supports sourceId parameter for Personalized PageRank
        primary_source = seed_paper_ids[0]
        results = self.graph.pageRank(
            resetProbability=self.reset_prob,
            maxIter=max_iter,
            sourceId=primary_source,
        )
        return results.vertices.select(
            F.col("id"),
            F.col("pagerank").alias("ppr_score"),
        )
