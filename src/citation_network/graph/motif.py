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
        smoothing: float = 1.0,
    ) -> DataFrame:
        """Detect papers whose graph PageRank far outstrips their organic citation counts.

        Identifies artificial citation ring boosting where few citations yield disproportionate PageRank.

        Every vertex receives a teleport floor of PageRank regardless of in-links, so only the
        excess above that floor (taken as the minimum observed score) is attributable to citations:
            Excess        = PageRank - min(PageRank)
            CitationShare = (n_citation + smoothing) / (sum(n_citation) + smoothing * N)
            AnomalyRatio  = Excess / (CitationShare * sum(Excess))
        Papers with no in-links have zero excess and are never flagged; papers with in-graph
        PageRank but few organic citations get a high ratio.
        """
        if smoothing <= 0:
            raise ValueError("smoothing must be > 0")

        # Join papers with PageRank
        joined = papers_df.select("id", "title", "venue", "year", "n_citation").join(
            pagerank_df.select(F.col("id"), F.col("global_pagerank")), on="id", how="inner"
        )

        stats = joined.agg(
            F.count("*").alias("n"),
            F.sum("n_citation").alias("total_citations"),
            F.min("global_pagerank").alias("baseline"),
            F.sum("global_pagerank").alias("total_pagerank"),
        ).collect()[0]
        n = stats["n"]
        if n == 0:
            return (
                joined.withColumn("expected_pagerank", F.lit(0.0))
                .withColumn("anomaly_ratio", F.lit(0.0))
                .withColumn("verdict", F.lit("✅ Organic Impact (Normal)"))
            )

        baseline = float(stats["baseline"])
        total_excess = float(stats["total_pagerank"]) - baseline * n
        citation_pool = float(stats["total_citations"] or 0) + smoothing * n

        expected_excess = (
            (F.col("n_citation") + F.lit(smoothing)) / F.lit(citation_pool) * F.lit(total_excess)
        )
        with_expected = joined.withColumn(
            "expected_pagerank", (F.lit(baseline) + expected_excess).cast("double")
        ).withColumn(
            "anomaly_ratio",
            F.when(
                expected_excess > 0,
                (F.col("global_pagerank") - F.lit(baseline)) / expected_excess,
            )
            .otherwise(F.lit(0.0))
            .cast("double"),
        )

        flagged = with_expected.withColumn(
            "verdict",
            F.when(
                F.col("anomaly_ratio") >= anomaly_threshold,
                F.lit("🚨 Citation Ring Booster Flagged"),
            ).otherwise(F.lit("✅ Organic Impact (Normal)")),
        ).sort(F.col("anomaly_ratio").desc())

        return flagged
