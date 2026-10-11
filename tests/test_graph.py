"""Unit tests for graph analytics core: PageRank, Community Detection, and Motif Finding."""

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.graph.builder import CitationGraphBuilder
from citation_network.graph.community import CommunityDetector
from citation_network.graph.motif import MotifAnalyzer
from citation_network.graph.pagerank import PageRankAnalyzer, compute_spearman_correlation


def test_graph_builder(sample_data_path):
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path)

        builder = CitationGraphBuilder(papers_df, citations_df)
        assert builder.vertices_df.count() == papers_df.count()
        assert builder.edges_df.count() == citations_df.count()
        assert isinstance(builder.is_graphframes_available(), bool)
    finally:
        spark.stop()


def test_pagerank_analyzer(sample_data_path):
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path)

        pr_analyzer = PageRankAnalyzer(
            vertices_df=papers_df,
            edges_df=citations_df,
            reset_prob=0.15,
        )

        # Global PageRank
        global_pr = pr_analyzer.run_global_pagerank(max_iter=5)
        assert global_pr.count() == papers_df.count()
        assert {"id", "global_pagerank"}.issubset(set(global_pr.columns))

        # Multi-seed Personalized PageRank
        seeds = ["p_001", "p_002"]
        ppr = pr_analyzer.run_personalized_pagerank(
            seed_paper_ids=seeds, max_iter=5, weights=[0.7, 0.3]
        )
        assert ppr.count() == papers_df.count()
        assert {"id", "ppr_score"}.issubset(set(ppr.columns))

        # Spearman correlation
        spearman_r = compute_spearman_correlation(
            papers_df.join(global_pr, on="id"),
            "global_pagerank",
            "n_citation",
        )
        assert isinstance(spearman_r, float)
        assert -1.0 <= spearman_r <= 1.0
    finally:
        spark.stop()


def test_community_detection(sample_data_path):
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path)

        detector = CommunityDetector(
            vertices_df=papers_df,
            edges_df=citations_df,
        )

        communities = detector.run_lpa(max_iter=3)
        assert communities.count() == papers_df.count()
        assert {"id", "community"}.issubset(set(communities.columns))

        bridges = CommunityDetector.compute_bridge_density(communities, citations_df)
        assert {"comm_a", "comm_b", "bridge_citations", "bridge_density"}.issubset(
            set(bridges.columns)
        )
    finally:
        spark.stop()


def test_motif_and_cartel_analyzer(sample_data_path):
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path)

        analyzer = MotifAnalyzer(edges_df=citations_df)
        cycles = analyzer.find_reciprocal_cycles()

        # In sample_data, p_007 and p_008 have reciprocal citations
        assert cycles.count() >= 1
        assert {"paper_a", "paper_b", "cycle_type", "audit_severity"}.issubset(set(cycles.columns))

        # Anomaly detection
        pr_analyzer = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
        global_pr = pr_analyzer.run_global_pagerank(max_iter=5)

        anomalies = MotifAnalyzer.detect_pagerank_anomalies(papers_df, global_pr)
        assert anomalies.count() == papers_df.count()
        assert {"id", "expected_pagerank", "anomaly_ratio", "verdict"}.issubset(
            set(anomalies.columns)
        )
    finally:
        spark.stop()
