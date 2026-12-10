"""Unified enterprise interface for the Citation Network Recommender System."""

from typing import Any

import pyspark.sql.functions as F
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

        item_factors_df = getattr(als_model, "item_factors_df", None) if als_model else None
        item_mapping_df = getattr(als_model, "item_mapping", None) if als_model else None

        # Submodules
        self.gap_detector = ResearchGapDetector(graph, citations_df, papers_df=papers_df)
        self.rising_star = RisingStarPredictor(papers_df, citations_df, pagerank_df)
        self.predatory_detector = PredatoryRingDetector(
            graph, papers_df, pagerank_df, citations_df=citations_df
        )
        self.venue_recommender = VenueRecommender(
            papers_df,
            pagerank_df,
            item_factors_df=item_factors_df,
            item_mapping_df=item_mapping_df,
        )
        self.hybrid_ranker = HybridRanker()
        self.pagerank_analyzer = PageRankAnalyzer(
            graph=graph, vertices_df=papers_df, edges_df=citations_df
        )

    def recommend_papers(
        self,
        user_read_paper_ids: list[str],
        candidate_papers_df: DataFrame,
        top_k: int = 10,
        user_id: str | None = None,
    ) -> DataFrame:
        """Feature 1: Hybrid personalized paper recommendation."""
        candidates = candidate_papers_df
        if (
            self.als_model is not None
            and "als_score" not in candidates.columns
            and hasattr(self.als_model, "score_candidates")
        ):
            try:
                if "user_idx" in candidates.columns or "user_id" in candidates.columns:
                    candidates = self.als_model.score_candidates(candidates)
                elif user_id is not None:
                    candidates = self.als_model.score_candidates(
                        candidates.withColumn("user_id", F.lit(user_id))
                    )
            except RuntimeError:
                pass

        ppr_df = self.pagerank_analyzer.run_personalized_pagerank(
            seed_paper_ids=user_read_paper_ids,
            max_iter=10,
        ).select("id", "ppr_score")

        return self.hybrid_ranker.rank(
            candidates_df=candidates,
            ppr_df=ppr_df,
            papers_meta_df=self.papers_df,
            top_k=top_k,
        )

    def find_research_gaps(
        self, min_size: int = 10, min_expected_bridges: float = 10.0
    ) -> DataFrame:
        """Feature 2: Detect research gaps between distant communities."""
        communities = self.gap_detector.detect_communities()
        return self.gap_detector.find_gaps(
            communities,
            min_community_size=min_size,
            min_expected_bridges=min_expected_bridges,
        )

    def predict_rising_stars(self, year_from: int | None = None, top_k: int = 20) -> DataFrame:
        """Feature 3: Predict emerging breakthrough papers."""
        return self.rising_star.predict(year_from=year_from, top_k=top_k)

    def detect_predatory_papers(self, anomaly_threshold: float = 3.0) -> DataFrame:
        """Feature 4: Detect citation rings and PageRank anomaly papers."""
        return self.predatory_detector.detect_pagerank_anomalies(anomaly_threshold)

    def detect_citation_cartels(self, min_pairs: int = 2) -> DataFrame:
        """Feature 4: Detect non-coauthor author pairs with repeated reciprocal cycles."""
        return self.predatory_detector.detect_citation_cartels(min_pairs=min_pairs)

    def recommend_venue(self, reference_ids: list[str], top_k: int = 5) -> DataFrame:
        """Feature 5: Recommend target venues based on cited references."""
        return self.venue_recommender.recommend_by_references(reference_ids, top_k=top_k)
