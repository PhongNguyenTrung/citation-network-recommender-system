"""Integration tests for ALSRecommender, HybridRanker, and CitationNetworkPlatform."""

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.features.platform import CitationNetworkPlatform
from citation_network.graph.pagerank import PageRankAnalyzer
from citation_network.recommender.als import ALSRecommender
from citation_network.recommender.hybrid import HybridRanker


def test_als_and_hybrid_recommender(sample_data_path: str):
    """Test ALS training, candidate scoring, and HybridRanker normalization."""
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

        pr = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
        ppr_df = pr.run_personalized_pagerank(["p_001"], max_iter=3).select("id", "ppr_score")

        hybrid = HybridRanker(alpha=0.5, beta=0.35, gamma=0.15, base_year=2017)
        ranked = hybrid.rank(user_recs, ppr_df, papers_df, top_k=5)
        assert {"id", "title", "venue", "year", "final_score", "als_score", "ppr_score"} == set(
            ranked.columns
        )
        assert ranked.count() > 0
    finally:
        spark.stop()


def test_platform_native_fallback(sample_data_path: str):
    """Test that CitationNetworkPlatform works end-to-end without GraphFrames."""
    spark = SparkSessionManager().build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path, clean_edges=True)
        pr = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
        global_pr_df = pr.run_global_pagerank(max_iter=3).select("id", "global_pagerank")

        platform = CitationNetworkPlatform(
            spark=spark,
            graph=None,
            papers_df=papers_df,
            citations_df=citations_df,
            pagerank_df=global_pr_df,
        )

        candidates_df = papers_df.select("id").withColumn(
            "als_score", papers_df["n_citation"].cast("double")
        )
        recs = platform.recommend_papers(["p_001", "p_002"], candidates_df, top_k=5)
        assert recs.count() > 0

        stars = platform.predict_rising_stars(year_from=2017, top_k=5)
        assert stars.count() > 0

        venues = platform.recommend_venue(["p_001", "p_002"], top_k=3)
        assert venues.count() > 0

        cycles = platform.predatory_detector.detect_reciprocal_cycles()
        assert "paper_a" in cycles.columns
    finally:
        spark.stop()
