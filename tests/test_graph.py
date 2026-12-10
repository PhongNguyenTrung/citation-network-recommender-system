"""Unit tests for graph analytics core: PageRank, Community Detection, and Motif Finding."""

import pytest

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.graph.builder import CitationGraphBuilder
from citation_network.graph.community import CommunityDetector
from citation_network.graph.motif import (
    SEVERITY_DATA_ERROR,
    SEVERITY_REVIEW,
    SEVERITY_SELF_CITATION,
    SEVERITY_UNCLASSIFIED,
    VERDICT_GEM,
    VERDICT_INFLATION,
    VERDICT_NORMAL,
    MotifAnalyzer,
)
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

        bridges = CommunityDetector.compute_bridge_density(
            communities, citations_df, min_community_size=1
        )
        assert {
            "comm_a",
            "comm_b",
            "bridge_citations",
            "bridge_density",
            "expected_bridges",
            "bridge_ratio",
        }.issubset(set(bridges.columns))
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
        assert {row["audit_severity"] for row in cycles.collect()} == {SEVERITY_UNCLASSIFIED}

        # Same year, different authors: the pair is kept for review
        classified = {
            (row["paper_a"], row["paper_b"]): row["audit_severity"]
            for row in analyzer.find_reciprocal_cycles(papers_df=papers_df).collect()
        }
        assert classified[("p_007", "p_008")] == SEVERITY_REVIEW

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


def test_pagerank_anomalies_separate_gems_from_inflated_citations():
    spark = SparkSessionManager().build()
    try:
        papers = spark.createDataFrame(
            [(pid, "t", "v", 2020, 0) for pid in ("u1", "u2", "u3", "u4")]
            + [(pid, "t", "v", 2020, 0) for pid in ("organic_1", "organic_2", "gem", "inflated")]
            + [("inflated_1990", "t", "v", 1990, 0)],
            ["id", "title", "venue", "year", "n_citation"],
        )
        pagerank = spark.createDataFrame(
            [("u1", 0.01), ("u2", 0.01), ("u3", 0.01), ("u4", 0.01)]
            + [("organic_1", 0.11), ("organic_2", 0.11), ("gem", 0.31), ("inflated", 0.03)]
            + [("inflated_1990", 0.03)],
            ["id", "global_pagerank"],
        )
        in_links = {"organic_1": 5, "organic_2": 5, "gem": 3, "inflated": 10, "inflated_1990": 10}
        edges = spark.createDataFrame(
            [(f"c_{dst}_{i}", dst) for dst, k in in_links.items() for i in range(k)],
            ["src", "dst"],
        )

        result = {
            row["id"]: row
            for row in MotifAnalyzer.detect_pagerank_anomalies(
                papers, pagerank, edges_df=edges, min_citations=3
            ).collect()
        }

        # n_citation is 0 everywhere: citations must come from the graph in-degree
        assert result["inflated"]["citations"] == 10
        # No in-links: PageRank sits at the teleport floor, never flagged
        assert result["u1"]["anomaly_ratio"] == 0.0
        assert result["u1"]["verdict"] == VERDICT_NORMAL
        assert result["organic_1"]["verdict"] == VERDICT_NORMAL
        # Few citations from influential papers: high PageRank per citation
        assert result["gem"]["anomaly_ratio"] > 3.0
        assert result["gem"]["verdict"] == VERDICT_GEM
        # Many citations bringing almost no PageRank
        assert result["inflated"]["anomaly_ratio"] < 1 / 3.0
        assert result["inflated"]["verdict"] == VERDICT_INFLATION
        # Same profile before 2000: cited by much younger papers, not evidence of inflation
        assert result["inflated_1990"]["verdict"] == VERDICT_NORMAL

        with pytest.raises(ValueError):
            MotifAnalyzer.detect_pagerank_anomalies(papers, pagerank, smoothing=0)
        with pytest.raises(ValueError):
            MotifAnalyzer.detect_pagerank_anomalies(papers, pagerank, anomaly_threshold=1.0)
        with pytest.raises(ValueError):
            MotifAnalyzer.detect_pagerank_anomalies(papers, pagerank, tail_share=0.5)
    finally:
        spark.stop()


def test_pagerank_anomalies_compare_papers_within_year_cohorts():
    spark = SparkSessionManager().build()
    try:
        rows = [("old_1", 1960, 0.51), ("old_2", 1960, 0.51)]
        rows += [(f"new_{i}", 2020, 0.02) for i in range(4)]
        rows += [("floor_1", 2020, 0.01), ("floor_2", 2020, 0.01)]
        papers = spark.createDataFrame(
            [(pid, "t", "v", year, 0) for pid, year, _ in rows],
            ["id", "title", "venue", "year", "n_citation"],
        )
        pagerank = spark.createDataFrame(
            [(pid, pr) for pid, _, pr in rows], ["id", "global_pagerank"]
        )
        edges = spark.createDataFrame(
            [
                (f"c_{pid}_{i}", pid)
                for pid, _, _ in rows
                if not pid.startswith("floor")
                for i in range(3)
            ],
            ["src", "dst"],
        )

        def verdicts(min_cohort_size: int) -> dict[str, str]:
            scored = MotifAnalyzer.detect_pagerank_anomalies(
                papers, pagerank, edges_df=edges, min_cohort_size=min_cohort_size
            )
            return {row["id"]: row["verdict"] for row in scored.collect()}

        # Old papers collect more PageRank per citation than new ones, as all their peers do
        assert set(verdicts(min_cohort_size=2).values()) == {VERDICT_NORMAL}
        # Against a single global cohort the age bias makes them look anomalous
        assert verdicts(min_cohort_size=100)["old_1"] == VERDICT_GEM
    finally:
        spark.stop()


def test_reciprocal_cycles_classified_and_grouped_into_cartels():
    spark = SparkSessionManager().build()
    try:
        papers = spark.createDataFrame(
            [
                ("a1", 2010, [("x", "X")]),
                ("a2", 2010, [("y", "Y")]),
                ("b1", 2011, [("x", "X")]),
                ("b2", 2011, [("y", "Y")]),
                ("s1", 2015, [("z", "Z"), ("w", "W")]),
                ("s2", 2015, [(None, " w ")]),  # same author w, missing id, padded name
                ("old", 1990, [("p", "P")]),
                ("new", 2005, [("q", "Q")]),
                ("n1", None, [("r", "R")]),
                ("n2", 2001, None),
                # u and v cite each other twice but also co-author g3: collaborators
                ("g1", 2012, [("u", "U")]),
                ("g2", 2012, [("v", "V")]),
                ("h1", 2013, [("u", "U")]),
                ("h2", 2013, [("v", "V")]),
                ("g3", 2014, [("u", "U"), ("v", "V")]),
                # one person split into two author ids
                ("d1", 2018, [("id_1", "Jane Doe")]),
                ("d2", 2018, [("id_2", " jane doe ")]),
            ],
            "id string, year int, authors array<struct<id:string,name:string>>",
        )
        pairs = [("a1", "a2"), ("b1", "b2"), ("s1", "s2"), ("old", "new"), ("n1", "n2")]
        pairs += [("g1", "g2"), ("h1", "h2"), ("d1", "d2")]
        edges = spark.createDataFrame(
            [edge for a, b in pairs for edge in ((a, b), (b, a))], ["src", "dst"]
        )

        classified = MotifAnalyzer(edges_df=edges).find_reciprocal_cycles(papers_df=papers)
        severity = {(r["paper_a"], r["paper_b"]): r["audit_severity"] for r in classified.collect()}
        assert severity == {
            ("a1", "a2"): SEVERITY_REVIEW,
            ("b1", "b2"): SEVERITY_REVIEW,
            ("s1", "s2"): SEVERITY_SELF_CITATION,
            ("new", "old"): SEVERITY_DATA_ERROR,
            ("n1", "n2"): SEVERITY_REVIEW,  # unknown year gap and authors: kept for review
            ("g1", "g2"): SEVERITY_REVIEW,
            ("h1", "h2"): SEVERITY_REVIEW,
            ("d1", "d2"): SEVERITY_SELF_CITATION,
        }

        cartels = MotifAnalyzer.find_citation_cartels(classified, papers, min_pairs=2).collect()
        assert [(r["author_1"], r["author_2"], r["reciprocal_pairs"]) for r in cartels] == [
            ("x", "y", 2)
        ]
    finally:
        spark.stop()


def test_bridge_ratio_includes_unconnected_pairs_and_corrects_for_size():
    spark = SparkSessionManager().build()
    try:
        # Three communities of 3 papers; A and B are dense and linked by 2 citations,
        # C is sparse and linked to A by 1 citation; B and C never cite each other.
        communities = spark.createDataFrame(
            [(f"{c}{i}", c) for c in "ABC" for i in range(3)], ["id", "community"]
        )
        internal = [("A0", "A1"), ("A1", "A2"), ("A2", "A0"), ("B0", "B1"), ("B1", "B2")]
        internal += [("B2", "B0"), ("A0", "A2"), ("B0", "B2"), ("C0", "C1")]
        edges = spark.createDataFrame(
            internal + [("A0", "B0"), ("B1", "A1"), ("C2", "A2")], ["src", "dst"]
        )

        bridges = {
            (r["comm_a"], r["comm_b"]): r
            for r in CommunityDetector.compute_bridge_density(
                communities, edges, min_community_size=3
            ).collect()
        }
        assert set(bridges) == {("A", "B"), ("A", "C"), ("B", "C")}
        assert bridges[("B", "C")]["bridge_citations"] == 0
        assert bridges[("B", "C")]["bridge_ratio"] == 0.0
        # volumes (citation endpoints) A=11, B=10, C=3 over 12 edges: expected(A, C) = 11 * 3 / 24
        assert bridges[("A", "C")]["expected_bridges"] == pytest.approx(33 / 24)
        assert bridges[("A", "C")]["bridge_ratio"] == pytest.approx(24 / 33)

        assert (
            CommunityDetector.compute_bridge_density(
                communities, edges, min_community_size=4
            ).count()
            == 0
        )
    finally:
        spark.stop()


def test_research_gaps_require_shared_specific_topics():
    spark = SparkSessionManager().build()
    try:
        topics = {
            "A": ["Computer science", "Machine learning", "Computer vision"],
            "B": ["Computer science", "Machine learning", "Computer vision"],
            "C": ["Computer science", "Cryptography", "Theory"],
            "D": ["Computer science", "Databases", "Distributed computing"],
            "E": ["Computer science", "Wireless", "Networking"],
        }
        papers = spark.createDataFrame(
            [(f"{c}{i}", [(t, 0.5) for t in topics[c]]) for c in topics for i in range(3)],
            "id string, fos array<struct<name:string,w:double>>",
        )
        communities = spark.createDataFrame(
            [(f"{c}{i}", c) for c in topics for i in range(3)], ["id", "community"]
        )
        edges = spark.createDataFrame(
            [("A0", "A1"), ("B0", "B1"), ("C0", "C1"), ("A2", "B2")], ["src", "dst"]
        )

        community_topics = CommunityDetector.community_topics(communities, papers, top_k=3)
        assert "Computer science" not in {r["topic"] for r in community_topics.collect()}

        def gaps(min_expected_bridges: float) -> list:
            return CommunityDetector.find_research_gaps(
                communities,
                edges,
                papers,
                min_community_size=3,
                min_shared_topics=2,
                min_expected_bridges=min_expected_bridges,
            ).collect()

        found = gaps(min_expected_bridges=1.0)
        # Other pairs share only the generic "Computer science": unrelated, not a gap
        assert [(r["comm_a"], r["comm_b"]) for r in found] == [("A", "B")]
        assert found[0]["shared_topic_names"] == ["Computer vision", "Machine learning"]
        assert found[0]["topic_similarity"] == 1.0
        # volumes A=3, B=3 over 4 edges: expected 9/8 bridges, 1 observed
        assert found[0]["gap_score"] == pytest.approx(1 - 8 / 9)
        # Too few expected bridges for the shortfall to mean anything
        assert gaps(min_expected_bridges=2.0) == []
    finally:
        spark.stop()


def test_community_profiles_report_median_year_and_top_venues():
    spark = SparkSessionManager().build()
    try:
        papers = spark.createDataFrame(
            [
                ("a1", 2010, "KDD"),
                ("a2", 2012, "KDD"),
                ("a3", 2014, "ICDM"),
                ("a4", 2016, "Unknown"),
                ("b1", 1995, "SIGCOMM"),
            ],
            ["id", "year", "venue"],
        )
        communities = spark.createDataFrame(
            [("a1", "A"), ("a2", "A"), ("a3", "A"), ("a4", "A"), ("b1", "B")],
            ["id", "community"],
        )
        profiles = {
            r["community"]: r
            for r in CommunityDetector.community_profiles(
                communities, papers, top_venues=2
            ).collect()
        }
        assert profiles["A"]["median_year"] == 2012
        assert profiles["A"]["top_venues"] == ["KDD", "ICDM"]  # "Unknown" is not a venue
        assert profiles["B"]["top_venues"] == ["SIGCOMM"]
    finally:
        spark.stop()


def test_research_gaps_weight_topics_by_specificity():
    spark = SparkSessionManager().build()
    try:
        broad = ["Mathematics", "Algorithm"]
        topics = {
            "A": broad + ["Cryptography", "Lattices"],
            "B": broad + ["Cryptography", "Lattices"],
            "C": broad + ["Databases", "Indexing"],
            "D": broad + ["Networking", "Wireless"],
        }
        topics.update({c: [f"Topic {c}", f"Field {c}"] for c in "EFGHI"})
        papers = spark.createDataFrame(
            [(f"{c}{i}", [(t, 0.5) for t in topics[c]]) for c in topics for i in range(2)],
            "id string, fos array<struct<name:string,w:double>>",
        )
        communities = spark.createDataFrame(
            [(f"{c}{i}", c) for c in topics for i in range(2)], ["id", "community"]
        )
        # Only internal citations: every pair of communities has zero bridges
        edges = spark.createDataFrame([(f"{c}0", f"{c}1") for c in topics], ["src", "dst"])

        gaps = {
            (r["comm_a"], r["comm_b"]): r
            for r in CommunityDetector.find_research_gaps(
                communities, edges, papers, min_community_size=2, min_expected_bridges=0.0
            ).collect()
        }
        # Broad fields sit in 4 of 9 communities: shared, but they weigh little
        assert gaps[("A", "B")]["topic_similarity"] == 1.0
        assert gaps[("A", "C")]["shared_topic_names"] == broad[::-1]
        assert gaps[("A", "C")]["topic_similarity"] < 0.25 < 2 / 6
        assert gaps[("A", "B")]["gap_score"] > gaps[("A", "C")]["gap_score"]
    finally:
        spark.stop()


def test_pagerank_anomalies_robust_to_giants_in_a_cohort():
    spark = SparkSessionManager().build()
    try:
        rows = [("giant", 3, 10.01)] + [(f"normal_{i}", 10, 0.12) for i in range(4)]
        rows += [("floor", 0, 0.01)]
        papers = spark.createDataFrame(
            [(pid, "t", "v", 2020, 0) for pid, _, _ in rows],
            ["id", "title", "venue", "year", "n_citation"],
        )
        pagerank = spark.createDataFrame(
            [(pid, pr) for pid, _, pr in rows], ["id", "global_pagerank"]
        )
        edges = spark.createDataFrame(
            [(f"c_{pid}_{i}", pid) for pid, k, _ in rows for i in range(k)], ["src", "dst"]
        )

        verdicts = {
            row["id"]: row["verdict"]
            for row in MotifAnalyzer.detect_pagerank_anomalies(
                papers, pagerank, edges_df=edges
            ).collect()
        }
        # A cohort-wide share would make the giant's excess the yardstick and flag the
        # ordinary papers as inflated; the median keeps them normal
        assert verdicts["giant"] == VERDICT_GEM
        assert {verdicts[f"normal_{i}"] for i in range(4)} == {VERDICT_NORMAL}
    finally:
        spark.stop()


def test_personalized_pagerank_reaches_citing_papers_from_dangling_seed():
    spark = SparkSessionManager().build()
    try:
        # "classic" cites nothing in the dataset; later papers build on it
        vertices = spark.createDataFrame(
            [(pid,) for pid in ("classic", "follow_1", "follow_2", "distant")], ["id"]
        )
        edges = spark.createDataFrame(
            [("follow_1", "classic"), ("follow_2", "follow_1"), ("distant", "follow_2")],
            ["src", "dst"],
        )
        analyzer = PageRankAnalyzer(vertices_df=vertices, edges_df=edges)

        def scores(direction: str) -> dict[str, float]:
            ppr = analyzer.run_personalized_pagerank(["classic"], max_iter=10, direction=direction)
            return {row["id"]: row["ppr_score"] for row in ppr.collect()}

        along_references = scores("out")
        assert along_references["follow_1"] == 0.0 and along_references["follow_2"] == 0.0

        both_ways = scores("both")
        assert min(both_ways[p] for p in ("follow_1", "follow_2", "distant")) > 0.0
        assert both_ways["follow_1"] > both_ways["distant"]

        with pytest.raises(ValueError):
            analyzer.run_personalized_pagerank(["classic"], direction="in")
    finally:
        spark.stop()


def _reference_pagerank(
    vertices: list[str],
    edges: list[tuple[str, str]],
    teleport: dict[str, float],
    damping: float,
    iterations: int,
) -> dict[str, float]:
    """Plain-Python power iteration of the formula in the report (no dangling redistribution)."""
    out_degree = {v: sum(1 for src, _ in edges if src == v) for v in vertices}
    ranks = {v: teleport.get(v, 0.0) for v in vertices}
    for _ in range(iterations):
        incoming = dict.fromkeys(vertices, 0.0)
        for src, dst in edges:
            incoming[dst] += ranks[src] / out_degree[src]
        ranks = {v: (1 - damping) * teleport.get(v, 0.0) + damping * incoming[v] for v in vertices}
    return ranks


PR_VERTICES = ["a", "b", "c", "d", "e"]
# "d" cites nothing (dangling), "e" is cited by nobody, a-b-c form a cycle with a shortcut
PR_EDGES = [("a", "b"), ("b", "c"), ("c", "a"), ("a", "c"), ("c", "d"), ("e", "a")]


def test_global_pagerank_matches_reference_power_iteration():
    spark = SparkSessionManager().build()
    try:
        vertices = spark.createDataFrame([(v,) for v in PR_VERTICES], ["id"])
        edges = spark.createDataFrame(PR_EDGES, ["src", "dst"])
        analyzer = PageRankAnalyzer(vertices_df=vertices, edges_df=edges, reset_prob=0.15)

        uniform = {v: 1 / len(PR_VERTICES) for v in PR_VERTICES}
        for iterations in (1, 2, 15):
            expected = _reference_pagerank(PR_VERTICES, PR_EDGES, uniform, 0.85, iterations)
            got = {
                row["id"]: row["global_pagerank"]
                for row in analyzer.run_global_pagerank(max_iter=iterations).collect()
            }
            assert got == pytest.approx(expected, abs=1e-12)

        # Without dangling vertices no rank leaks: a 3-cycle stays uniform and sums to 1
        cycle = PageRankAnalyzer(
            vertices_df=spark.createDataFrame([("x",), ("y",), ("z",)], ["id"]),
            edges_df=spark.createDataFrame([("x", "y"), ("y", "z"), ("z", "x")], ["src", "dst"]),
        ).run_global_pagerank(max_iter=10)
        scores = [row["global_pagerank"] for row in cycle.collect()]
        assert scores == pytest.approx([1 / 3] * 3, abs=1e-12)
    finally:
        spark.stop()


def test_personalized_pagerank_matches_reference_and_normalizes_seeds():
    spark = SparkSessionManager().build()
    try:
        vertices = spark.createDataFrame([(v,) for v in PR_VERTICES], ["id"])
        edges = spark.createDataFrame(PR_EDGES, ["src", "dst"])
        analyzer = PageRankAnalyzer(vertices_df=vertices, edges_df=edges, reset_prob=0.15)

        def ppr(seeds: list[str], weights: list[float] | None = None) -> dict[str, float]:
            df = analyzer.run_personalized_pagerank(
                seeds, max_iter=10, weights=weights, direction="out"
            )
            return {row["id"]: row["ppr_score"] for row in df.collect()}

        expected = _reference_pagerank(PR_VERTICES, PR_EDGES, {"a": 0.75, "e": 0.25}, 0.85, 10)
        assert ppr(["a", "e"], [3.0, 1.0]) == pytest.approx(expected, abs=1e-12)

        # A seed listed twice adds up its weights instead of losing one of them
        assert ppr(["a", "a", "e"]) == pytest.approx(
            _reference_pagerank(PR_VERTICES, PR_EDGES, {"a": 2 / 3, "e": 1 / 3}, 0.85, 10),
            abs=1e-12,
        )
        # A seed missing from the graph leaves its share to the seeds that are present
        assert ppr(["a", "ghost"]) == pytest.approx(ppr(["a"]), abs=1e-12)
        # No seed in the graph: no walk starts anywhere
        assert set(ppr(["ghost"]).values()) == {0.0}
    finally:
        spark.stop()


class _StubGraphFrame:
    """Mimics the GraphFrames pageRank contract on top of the native engine."""

    def __init__(self, vertices, edges):
        self.vertices = vertices
        self.edges = edges
        self.calls: list[dict] = []

    def pageRank(self, resetProbability=0.15, sourceId=None, maxIter=None, tol=None):  # noqa: N802
        # Same check as graphframes.GraphFrame.pageRank
        assert (maxIter is None) != (tol is None), "Exactly one of maxIter or tol should be set."
        self.calls.append({"sourceId": sourceId, "maxIter": maxIter})
        native = PageRankAnalyzer(
            vertices_df=self.vertices, edges_df=self.edges, reset_prob=resetProbability
        )
        if sourceId is None:
            scores = native.run_global_pagerank(max_iter=maxIter).withColumnRenamed(
                "global_pagerank", "pagerank"
            )
        else:
            scores = native.run_personalized_pagerank(
                [sourceId], max_iter=maxIter, direction="out"
            ).withColumnRenamed("ppr_score", "pagerank")

        class _Result:
            pass

        result = _Result()
        result.vertices = self.vertices.join(scores, on="id")
        return result


def test_pagerank_graphframes_path_matches_native_engine():
    spark = SparkSessionManager().build()
    try:
        vertices = spark.createDataFrame([(v,) for v in PR_VERTICES], ["id"])
        edges = spark.createDataFrame(PR_EDGES, ["src", "dst"])
        stub = _StubGraphFrame(vertices, edges)
        via_graph = PageRankAnalyzer(graph=stub)
        native = PageRankAnalyzer(vertices_df=vertices, edges_df=edges)

        def collect(df, col):
            return {row["id"]: row[col] for row in df.collect()}

        assert collect(via_graph.run_global_pagerank(max_iter=8), "global_pagerank") == (
            pytest.approx(collect(native.run_global_pagerank(max_iter=8), "global_pagerank"))
        )

        # Multi-seed PPR is the weighted sum of single-source walks, one call per distinct seed
        stub.calls.clear()
        seeds, weights = ["a", "e", "a"], [1.0, 2.0, 1.0]
        got = collect(
            via_graph.run_personalized_pagerank(seeds, 8, weights, direction="out"), "ppr_score"
        )
        want = collect(
            native.run_personalized_pagerank(seeds, 8, weights, direction="out"), "ppr_score"
        )
        assert got == pytest.approx(want, abs=1e-12)
        assert sorted(call["sourceId"] for call in stub.calls) == ["a", "e"]

        # direction="both" never uses the directed GraphFrames walk
        stub.calls.clear()
        via_graph.run_personalized_pagerank(["a"], 3).collect()
        assert stub.calls == []
    finally:
        spark.stop()


def test_lpa_converges_instead_of_swapping_labels():
    spark = SparkSessionManager().build()
    try:

        def lpa(pairs: list[tuple[str, str]], max_iter: int) -> dict[str, str]:
            ids = sorted({v for pair in pairs for v in pair})
            detector = CommunityDetector(
                vertices_df=spark.createDataFrame([(v,) for v in ids], ["id"]),
                edges_df=spark.createDataFrame(pairs, ["src", "dst"]),
            )
            return {row["id"]: row["community"] for row in detector.run_lpa(max_iter).collect()}

        graphs = {
            "dyad": [("a", "b")],
            "path": [("a", "b"), ("b", "c")],
            # hub "z" sorts after its leaves, so the tie-break alone cannot settle it
            "star": [("a", "z"), ("b", "z"), ("c", "z")],
        }
        for name, pairs in graphs.items():
            for max_iter in (2, 3, 6):
                labels = lpa(pairs, max_iter)
                assert len(set(labels.values())) == 1, (name, max_iter, labels)

        # Two triangles joined by one edge stay two communities, and the result is stable
        barbell = [("a", "b"), ("b", "c"), ("c", "a"), ("x", "y"), ("y", "z"), ("z", "x")]
        barbell.append(("c", "x"))
        labels = lpa(barbell, 5)
        assert labels["a"] == labels["b"] == labels["c"]
        assert labels["x"] == labels["y"] == labels["z"]
        assert labels["a"] != labels["x"]
        assert lpa(barbell, 6) == labels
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
