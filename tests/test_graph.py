"""Unit tests for graph analytics core: PageRank, Community Detection, and Motif Finding."""

import pytest

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.graph.builder import CitationGraphBuilder
from citation_network.graph.community import CommunityDetector
from citation_network.graph.motif import MotifAnalyzer
from citation_network.graph.pagerank import PageRankAnalyzer, compute_spearman_correlation
from citation_network.utils.checkpoint import LineageCheckpointer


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


def test_lineage_checkpointer_disabled_is_noop():
    ckpt = LineageCheckpointer(None, "pagerank")
    sentinel = object()
    assert not ckpt.enabled
    assert ckpt.materialize(sentinel, "edges") is sentinel
    assert ckpt.maybe_checkpoint(sentinel, 5, "ranks") is sentinel

    with pytest.raises(ValueError):
        LineageCheckpointer("/tmp/ckpt", "pagerank", interval=0)

    # Each run gets an isolated directory so earlier lazy results are never overwritten
    assert (
        LineageCheckpointer("/tmp/ckpt", "pagerank").run_dir
        != LineageCheckpointer("/tmp/ckpt", "pagerank").run_dir
    )


def test_checkpointed_graph_algorithms_match_lazy(sample_data_path, tmp_path):
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path)
        ckpt_dir = str(tmp_path / "ckpt")

        def as_dict(df, value_col):
            return {row["id"]: row[value_col] for row in df.collect()}

        lazy_pr = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
        ckpt_pr = PageRankAnalyzer(
            vertices_df=papers_df,
            edges_df=citations_df,
            checkpoint_dir=ckpt_dir,
            checkpoint_interval=2,
        )

        expected_global = as_dict(lazy_pr.run_global_pagerank(max_iter=5), "global_pagerank")
        actual_global = as_dict(ckpt_pr.run_global_pagerank(max_iter=5), "global_pagerank")
        assert actual_global.keys() == expected_global.keys()
        for paper_id, score in expected_global.items():
            assert actual_global[paper_id] == pytest.approx(score, abs=1e-12)

        seeds = ["p_001", "p_002"]
        expected_ppr = as_dict(
            lazy_pr.run_personalized_pagerank(seeds, max_iter=5, weights=[0.7, 0.3]), "ppr_score"
        )
        actual_ppr = as_dict(
            ckpt_pr.run_personalized_pagerank(seeds, max_iter=5, weights=[0.7, 0.3]), "ppr_score"
        )
        for paper_id, score in expected_ppr.items():
            assert actual_ppr[paper_id] == pytest.approx(score, abs=1e-12)

        expected_lpa = as_dict(
            CommunityDetector(vertices_df=papers_df, edges_df=citations_df).run_lpa(max_iter=3),
            "community",
        )
        actual_lpa = as_dict(
            CommunityDetector(
                vertices_df=papers_df,
                edges_df=citations_df,
                checkpoint_dir=ckpt_dir,
                checkpoint_interval=1,
            ).run_lpa(max_iter=3),
            "community",
        )
        assert actual_lpa == expected_lpa

        # Two PageRank runs + one LPA run, each in its own directory
        run_dirs = sorted(p.name.split("-")[0] for p in (tmp_path / "ckpt").iterdir())
        assert run_dirs == ["lpa", "pagerank", "pagerank"]
    finally:
        spark.stop()


def test_lpa_keeps_isolated_vertices():
    spark = SparkSessionManager().build()
    try:
        vertices = spark.createDataFrame([("a",), ("b",), ("c",), ("z",)], ["id"])
        edges = spark.createDataFrame([("a", "b"), ("b", "c")], ["src", "dst"])

        for max_iter in (0, 1, 3):
            communities = {
                row["id"]: row["community"]
                for row in CommunityDetector(vertices_df=vertices, edges_df=edges)
                .run_lpa(max_iter=max_iter)
                .collect()
            }
            assert set(communities) == {"a", "b", "c", "z"}
            assert communities["z"] == "z"
    finally:
        spark.stop()


def test_pagerank_anomalies_ignore_uncited_papers_without_in_links():
    spark = SparkSessionManager().build()
    try:
        papers = spark.createDataFrame(
            [
                ("organic_1", "t", "v", 2020, 100),
                ("organic_2", "t", "v", 2020, 100),
                ("uncited", "t", "v", 2020, 0),  # no in-links: PageRank sits at teleport floor
                ("boosted", "t", "v", 2020, 0),  # high PageRank without organic citations
            ],
            ["id", "title", "venue", "year", "n_citation"],
        )
        pagerank = spark.createDataFrame(
            [("organic_1", 0.3), ("organic_2", 0.3), ("uncited", 0.05), ("boosted", 0.3)],
            ["id", "global_pagerank"],
        )

        result = {
            row["id"]: row
            for row in MotifAnalyzer.detect_pagerank_anomalies(papers, pagerank).collect()
        }

        assert result["uncited"]["anomaly_ratio"] == 0.0
        assert result["uncited"]["verdict"].startswith("✅")
        assert result["organic_1"]["verdict"].startswith("✅")
        assert result["boosted"]["anomaly_ratio"] > 3.0
        assert result["boosted"]["verdict"].startswith("🚨")

        with pytest.raises(ValueError):
            MotifAnalyzer.detect_pagerank_anomalies(papers, pagerank, smoothing=0)
    finally:
        spark.stop()


def test_spearman_handles_ties_like_scipy():
    from scipy.stats import spearmanr

    spark = SparkSessionManager().build()
    try:
        cases = [
            # heavy ties, like citation counts stuck at 0
            ([0, 0, 0, 0, 1, 2, 5, 9], [0.1, 0.1, 0.2, 0.1, 0.3, 0.3, 0.5, 0.9]),
            ([1, 2, 2, 3, 4, 4, 4, 5], [2, 1, 3, 3, 5, 4, 6, 6]),
            ([5, 4, 3, 2, 1], [1, 2, 3, 4, 5]),
        ]
        for xs, ys in cases:
            df = spark.createDataFrame(
                [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)], ["a", "b"]
            )
            expected = round(float(spearmanr(xs, ys).statistic), 4)
            assert compute_spearman_correlation(df, "a", "b") == pytest.approx(expected, abs=1e-4)

        # Perfectly monotonic with ties must be exactly 1.0 (row_number ranks broke this)
        tied = spark.createDataFrame(
            [(0.0, 0.1), (0.0, 0.1), (0.0, 0.1), (1.0, 0.5), (2.0, 0.9)], ["a", "b"]
        )
        assert compute_spearman_correlation(tied, "a", "b") == 1.0

        # Nulls are ignored; constant or too-short inputs return 0.0
        with_nulls = spark.createDataFrame(
            [(1.0, 1.0), (2.0, 2.0), (None, 3.0), (3.0, None), (4.0, 4.0)], "a double, b double"
        )
        assert compute_spearman_correlation(with_nulls, "a", "b") == 1.0
        constant = spark.createDataFrame([(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)], ["a", "b"])
        assert compute_spearman_correlation(constant, "a", "b") == 0.0
        single = spark.createDataFrame([(1.0, 1.0)], ["a", "b"])
        assert compute_spearman_correlation(single, "a", "b") == 0.0
    finally:
        spark.stop()
