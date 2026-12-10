"""Integration tests for ALSRecommender, HybridRanker, and CitationNetworkPlatform."""

import pytest

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.features.platform import CitationNetworkPlatform
from citation_network.features.research_gap import ResearchGapDetector
from citation_network.features.venue_recommender import VenueRecommender
from citation_network.graph.pagerank import PageRankAnalyzer
from citation_network.recommender.als import ALSRecommender
from citation_network.recommender.hybrid import HybridRanker


def test_als_and_hybrid_recommender(sample_data_path: str):
    """Test ALS training, candidate scoring, factor loading, and HybridRanker normalization."""
    spark = SparkSessionManager().build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path, clean_edges=True)
        interactions_df = pipeline.create_interactions_df(papers_df, citations_df)

        als = ALSRecommender(rank=4, max_iter=3, reg_param=0.1, seed=42)
        als.fit(interactions_df)

        scored = als.score_candidates(interactions_df.select("user_idx", "item_idx", "item_id"))
        assert {"id", "als_score"}.issubset(scored.columns)
        assert scored.count() > 0

        first_user = interactions_df.select("user_id").first()["user_id"]
        user_recs = als.recommend_for_user(first_user, top_k=5)
        assert {"id", "als_score"} == set(user_recs.columns)
        assert user_recs.count() > 0

        # Pre-materialized factor workflow (without ALSModel instance)
        als_from_factors = ALSRecommender(rank=4)
        als_from_factors.set_factors(
            als.user_factors_df,
            als.item_factors_df,
            user_mapping=als.user_mapping,
            item_mapping=als.item_mapping,
        )
        factor_recs = als_from_factors.recommend_for_user(first_user, top_k=5)
        assert factor_recs.count() == user_recs.count()
        batch_recs = als_from_factors.recommend_for_users(num_items=3)
        assert {"user_idx", "user_id", "item_idx", "id", "als_score", "rank"} == set(
            batch_recs.columns
        )

        # Missing mappings raise an explicit error
        als_no_map = ALSRecommender(rank=4)
        als_no_map.set_factors(als.user_factors_df, als.item_factors_df)
        with pytest.raises(RuntimeError):
            als_no_map.score_candidates(interactions_df.select("user_id", "item_id"))

        pr = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
        ppr_df = pr.run_personalized_pagerank(["p_001"], max_iter=3).select("id", "ppr_score")

        hybrid = HybridRanker(alpha=0.5, beta=0.35, gamma=0.15, base_year=2017)
        ranked = hybrid.rank(user_recs, ppr_df, papers_df, top_k=5)
        assert {"id", "title", "venue", "year", "final_score", "als_score", "ppr_score"} == set(
            ranked.columns
        )
        assert ranked.count() > 0

        # HybridRanker handles candidates without an `als_score` column
        id_only = papers_df.select("id")
        ranked_no_als = hybrid.rank(id_only, ppr_df, papers_df, top_k=5)
        assert ranked_no_als.count() > 0
        assert all(r["als_score"] == 0.0 for r in ranked_no_als.collect())
    finally:
        spark.stop()


def test_hybrid_ranker_never_lifts_unscored_papers_and_keeps_missing_years():
    spark = SparkSessionManager().build()
    try:
        papers = spark.createDataFrame(
            [("hi", "T1", "V", 2019), ("lo", "T2", "V", 2019), ("none", "T3", "V", None)],
            "id string, title string, venue string, year int",
        )
        # Implicit-ALS dot products can be negative; "none" has no ALS score at all
        candidates = spark.createDataFrame([("hi", 1.2), ("lo", -0.3)], ["id", "als_score"])
        ppr = spark.createDataFrame(
            [("hi", 0.0), ("lo", 0.0), ("none", 0.0)], "id string, ppr_score double"
        )

        ranked = HybridRanker(alpha=1.0, beta=0.0, gamma=0.0).rank(candidates, ppr, papers, top_k=3)
        rows = ranked.collect()
        scores = {r["id"]: r["final_score"] for r in rows}
        assert scores == pytest.approx({"hi": 1.0, "lo": 0.0, "none": 0.0})
        assert {r["id"]: r["year"] for r in rows}["none"] is None
        assert {r["id"]: r["als_score"] for r in rows}["none"] == 0.0

        # A paper with no year gets no recency boost
        recency_only = HybridRanker(alpha=0.0, beta=0.0, gamma=1.0, base_year=2015)
        boosts = {
            r["id"]: r["final_score"]
            for r in recency_only.rank(candidates, ppr, papers, 3).collect()
        }
        assert boosts["none"] == 0.0 and boosts["hi"] > 0.0
    finally:
        spark.stop()


def test_platform_native_fallback(sample_data_path: str):
    """Test that CitationNetworkPlatform works end-to-end without GraphFrames."""
    spark = SparkSessionManager().build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path, clean_edges=True)
        interactions_df = pipeline.create_interactions_df(papers_df, citations_df)
        als = ALSRecommender(rank=4, max_iter=3, reg_param=0.1, seed=42)
        als.fit(interactions_df)

        pr = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
        global_pr_df = pr.run_global_pagerank(max_iter=3).select("id", "global_pagerank")

        platform = CitationNetworkPlatform(
            spark=spark,
            graph=None,
            papers_df=papers_df,
            citations_df=citations_df,
            pagerank_df=global_pr_df,
            als_model=als,
        )

        first_user = interactions_df.select("user_id").first()["user_id"]
        recs_via_als = platform.recommend_papers(
            ["p_001", "p_002"], papers_df.select("id"), top_k=5, user_id=first_user
        )
        assert recs_via_als.count() > 0

        stars = platform.predict_rising_stars(top_k=5)
        assert stars.count() > 0

        venues = platform.recommend_venue(["p_001", "p_002"], top_k=3)
        assert venues.count() > 0
        assert "venue_score" in venues.columns

        # VenueRecommender without ALS factors fills missing PageRank as 0.0 (not 1.0)
        empty_pr = spark.createDataFrame([], "id string, global_pagerank double")
        vr_no_pr = VenueRecommender(papers_df, empty_pr).recommend_by_references(["p_001"], top_k=3)
        assert all(r["prestige_score"] == 0.0 for r in vr_no_pr.collect())

        cycles = platform.predatory_detector.detect_reciprocal_cycles()
        assert "paper_a" in cycles.columns
        cartels = platform.detect_citation_cartels(min_pairs=2)
        assert {"author_1", "author_2", "reciprocal_pairs"} == set(cartels.columns)

        # ResearchGapDetector fallback when `fos` column is absent uses consistent schema
        no_fos_papers = papers_df.drop("fos")
        gap_detector = ResearchGapDetector(None, citations_df, papers_df=no_fos_papers)
        comms = gap_detector.detect_communities(max_iter=2)
        gaps = gap_detector.find_gaps(
            comms, min_community_size=1, density_threshold=1.0, min_expected_bridges=0.0
        )
        assert {"comm_a", "comm_b", "bridge_ratio", "gap_score"}.issubset(set(gaps.columns))
    finally:
        spark.stop()
