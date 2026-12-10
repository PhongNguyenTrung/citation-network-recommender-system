"""Feature 4: Predatory Paper and Citation Ring Anomaly Detector."""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from citation_network.graph.motif import VERDICT_INFLATION, MotifAnalyzer


class PredatoryRingDetector:
    """Detects fraudulent reciprocal citation rings and anomalous PageRank inflations."""

    def __init__(
        self,
        graph: Any,
        papers_df: DataFrame,
        pagerank_df: DataFrame,
        citations_df: DataFrame | None = None,
    ):
        self.graph = graph
        self.papers_df = papers_df
        self.pagerank_df = pagerank_df
        self.citations_df = citations_df

    def detect_reciprocal_cycles(self, max_year_gap: int = 1) -> DataFrame:
        """Identify direct 2-cycles: paper A cites B and paper B cites A (rare in valid academic DAGs)."""
        analyzer = MotifAnalyzer(
            graph=self.graph,
            edges_df=self.citations_df,
        )
        return analyzer.find_reciprocal_cycles(papers_df=self.papers_df, max_year_gap=max_year_gap)

    def detect_citation_cartels(self, min_pairs: int = 2, max_year_gap: int = 1) -> DataFrame:
        """Identify non-coauthor author pairs appearing repeatedly across REVIEW reciprocal pairs."""
        classified = self.detect_reciprocal_cycles(max_year_gap=max_year_gap)
        return MotifAnalyzer.find_citation_cartels(classified, self.papers_df, min_pairs=min_pairs)

    def detect_pagerank_anomalies(self, anomaly_ratio_threshold: float = 3.0) -> DataFrame:
        """Flag papers whose citations bring far less PageRank than their count predicts.

        Citations coming mostly from low-impact papers are the footprint of citation rings;
        the opposite case (high PageRank from few citations) is a hidden gem, not fraud.
        """
        edges_df = (
            self.citations_df
            if self.citations_df is not None
            else (self.graph.edges if hasattr(self.graph, "edges") else None)
        )
        scored = MotifAnalyzer.detect_pagerank_anomalies(
            self.papers_df,
            self.pagerank_df,
            anomaly_threshold=anomaly_ratio_threshold,
            edges_df=edges_df,
        ).filter(F.col("verdict") == VERDICT_INFLATION)

        return scored.select(
            "id",
            "title",
            "venue",
            "year",
            "citations",
            "global_pagerank",
            "anomaly_ratio",
        ).orderBy(F.col("anomaly_ratio").asc())
