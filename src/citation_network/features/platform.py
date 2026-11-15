"""Unified enterprise interface for the Citation Network Recommender System."""

from typing import Any

from pyspark.sql import DataFrame

from citation_network.features.predatory_detector import PredatoryRingDetector
from citation_network.features.research_gap import ResearchGapDetector
from citation_network.features.rising_star import RisingStarPredictor
from citation_network.features.venue_recommender import VenueRecommender
from citation_network.graph.pagerank import PageRankAnalyzer
from citation_network.recommender.hybrid import HybridRanker


class CitationNetworkPlatform:
    """Big Data Recommender System Platform – Academic Citation Network.

    Stack: Spark GraphX / GraphFrames + MLlib ALS + AMiner DBLP
    Unifies all 5 platform capabilities on top of a shared graph & ALS infrastructure.
    """

    def __init__(
        self,
        spark: Any,
        graph: Any,
        papers_df: DataFrame,
        citations_df: DataFrame,
        pagerank_df: DataFrame,
        als_model: Any | None = None,
    ):
        self.spark = spark
        self.graph = graph
        self.papers_df = papers_df
        self.citations_df = citations_df
        self.pagerank_df = pagerank_df
        self.als_model = als_model

        # Submodules
        self.gap_detector = ResearchGapDetector(graph, citations_df, papers_df=papers_df)
        self.rising_star = RisingStarPredictor(papers_df, citations_df, pagerank_df)
        self.predatory_detector = PredatoryRingDetector(
            graph, papers_df, pagerank_df, citations_df=citations_df
        )
        self.venue_recommender = VenueRecommender(papers_df, pagerank_df)
        self.hybrid_ranker = HybridRanker()
        self.pagerank_analyzer = PageRankAnalyzer(
            graph=graph, vertices_df=papers_df, edges_df=citations_df
        )

    def recommend_papers(
        self,
        user_read_paper_ids: list[str],
        candidate_papers_df: DataFrame,
        top_k: int = 10,
    ) -> DataFrame:
        """Feature 1: Hybrid personalized paper recommendation."""
        ppr_df = self.pagerank_analyzer.run_personalized_pagerank(
            seed_paper_ids=user_read_paper_ids,
            reset_probability=0.15,
            max_iter=10,
        ).select("id", "ppr_score")

        return self.hybrid_ranker.rank(
            candidates_df=candidate_papers_df,
            ppr_df=ppr_df,
            papers_meta_df=self.papers_df,
            top_k=top_k,
        )

    def find_research_gaps(self, min_size: int = 10) -> DataFrame:
        """Feature 2: Detect research gaps between distant communities."""
        communities = self.gap_detector.detect_communities()
        return self.gap_detector.find_gaps(communities, min_community_size=min_size)

    def predict_rising_stars(self, year_from: int = 2021, top_k: int = 20) -> DataFrame:
        """Feature 3: Predict emerging breakthrough papers."""
        return self.rising_star.predict(year_from=year_from, top_k=top_k)

    def detect_predatory_papers(self, anomaly_threshold: float = 3.0) -> DataFrame:
        """Feature 4: Detect citation rings and PageRank anomaly papers."""
        return self.predatory_detector.detect_pagerank_anomalies(anomaly_threshold)

    def recommend_venue(self, reference_ids: list[str], top_k: int = 5) -> DataFrame:
        """Feature 5: Recommend target venues based on cited references."""
        return self.venue_recommender.recommend_by_references(reference_ids, top_k=top_k)
