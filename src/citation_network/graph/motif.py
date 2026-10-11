"""Graph motif analytics and citation ring fraud detection (Feature 4).

Executes reciprocal 2-cycle motif searches (A ⟷ B) and PageRank inflation anomaly analysis
to uncover predatory publication cartels and artificial citation boosting.
"""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class MotifAnalyzer:
    """Detects structural motif anomalies and reciprocal citation rings in citation networks."""

    def __init__(
        self,
        graph: Any = None,
        edges_df: DataFrame | None = None,
    ):
        self.graph = graph
        if graph is not None and hasattr(graph, "edges"):
            self.edges_df = graph.edges
        else:
            self.edges_df = edges_df

    def find_reciprocal_cycles(self) -> DataFrame:
        """Uncover reciprocal 2-cycles where Paper A cites Paper B and Paper B cites Paper A (A ⟷ B).

        Academic citation networks are approximately Directed Acyclic Graphs (DAGs).
        Reciprocal citations within the same time window indicate high-risk citation cartel collusion.
        """
        if self.graph is not None and hasattr(self.graph, "find"):
            try:
                motifs = self.graph.find("(a)-[e1]->(b); (b)-[e2]->(a)").filter("a.id < b.id")
                return motifs.select(
                    F.col("a.id").alias("paper_a"),
                    F.col("b.id").alias("paper_b"),
                    F.lit("Reciprocal 2-cycle (A ⟷ B)").alias("cycle_type"),
                    F.lit("HIGH RISK CARTEL").alias("audit_severity"),
                )
            except Exception:
                pass

        # Native distributed self-join fallback on edges DataFrame
        if self.edges_df is None:
            raise ValueError("Edges DataFrame must be provided to find motifs.")

        e1 = self.edges_df.select(F.col("src").alias("src_a"), F.col("dst").alias("dst_a"))
        e2 = self.edges_df.select(F.col("src").alias("src_b"), F.col("dst").alias("dst_b"))

        cartels = (
            e1.join(
                e2,
                (F.col("src_a") == F.col("dst_b"))
                & (F.col("dst_a") == F.col("src_b"))
                & (F.col("src_a") < F.col("dst_a")),
                "inner",
            )
            .select(
                F.col("src_a").alias("paper_a"),
                F.col("dst_a").alias("paper_b"),
                F.lit("Reciprocal 2-cycle (A ⟷ B)").alias("cycle_type"),
                F.lit("HIGH RISK CARTEL").alias("audit_severity"),
            )
            .distinct()
        )

        return cartels

    @staticmethod
    def detect_pagerank_anomalies(
        papers_df: DataFrame,
        pagerank_df: DataFrame,
        anomaly_threshold: float = 3.0,
        epsilon: float = 1e-6,
    ) -> DataFrame:
        """Detect papers whose graph PageRank far outstrips their organic citation counts.

        Identifies artificial citation ring boosting where few citations yield disproportionate PageRank.
        Formula: AnomalyRatio = ActualPageRank / (ExpectedPageRank + epsilon)
        """
        # Join papers with PageRank
        joined = papers_df.select("id", "title", "venue", "year", "n_citation").join(
            pagerank_df.select(F.col("id"), F.col("global_pagerank")), on="id", how="inner"
        )

        total_citations = joined.agg(F.sum("n_citation")).collect()[0][0] or 1.0

        # Expected PageRank proportional to citation share
        with_expected = joined.withColumn(
            "expected_pagerank",
            (F.col("n_citation") / F.lit(total_citations)).cast("double"),
        ).withColumn(
            "anomaly_ratio",
            (F.col("global_pagerank") / (F.col("expected_pagerank") + F.lit(epsilon))).cast(
                "double"
            ),
        )

        flagged = with_expected.withColumn(
            "verdict",
            F.when(
                F.col("anomaly_ratio") >= anomaly_threshold,
                F.lit("🚨 Citation Ring Booster Flagged"),
            ).otherwise(F.lit("✅ Organic Impact (Normal)")),
        ).sort(F.col("anomaly_ratio").desc())

        return flagged
