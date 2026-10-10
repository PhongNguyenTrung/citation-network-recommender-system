"""Feature 4: Predatory Paper and Citation Ring Anomaly Detector."""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class PredatoryRingDetector:
    """Detects fraudulent reciprocal citation rings and anomalous PageRank inflations."""

    def __init__(self, graph: Any, papers_df: DataFrame, pagerank_df: DataFrame):
        self.graph = graph
        self.papers_df = papers_df
        self.pagerank_df = pagerank_df

    def detect_reciprocal_cycles(self) -> DataFrame:
        """Identify direct 2-cycles: paper A cites B and paper B cites A (rare in valid academic DAGs)."""
        # GraphFrames motif finding: (a)-[e1]->(b); (b)-[e2]->(a)
        cycles = self.graph.find("(a)-[e1]->(b); (b)-[e2]->(a)").filter("a.id < b.id")
        return cycles.select(
            F.col("a.id").alias("paper_a"),
            F.col("b.id").alias("paper_b"),
        )

    def detect_pagerank_anomalies(self, anomaly_ratio_threshold: float = 3.0) -> DataFrame:
        """Flag papers whose PageRank score is vastly disproportionate to organic citation count."""
        total_citations = self.papers_df.select(F.sum("n_citation")).collect()[0][0] or 1

        scored = (
            self.pagerank_df.join(self.papers_df, "id")
            .withColumn(
                "expected_pr",
                (F.col("n_citation") / float(total_citations)) + 1e-6,
            )
            .withColumn(
                "anomaly_ratio",
                F.col("global_pagerank") / F.col("expected_pr"),
            )
            .filter(F.col("anomaly_ratio") > anomaly_ratio_threshold)
        )

        return scored.select(
            "id",
            "title",
            "venue",
            "n_citation",
            "global_pagerank",
            "anomaly_ratio",
        ).orderBy(F.col("anomaly_ratio").desc())
