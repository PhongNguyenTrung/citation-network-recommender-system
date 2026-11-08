"""Graph motif analytics and citation ring fraud detection (Feature 4).

Executes reciprocal 2-cycle motif searches (A ⟷ B) and PageRank-per-citation analysis
to uncover predatory publication cartels and artificial citation boosting.
"""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import Column, DataFrame

# Reciprocal pair categories (`audit_severity`)
SEVERITY_DATA_ERROR = "LIKELY DATA ERROR"
SEVERITY_SELF_CITATION = "SELF-CITATION"
SEVERITY_REVIEW = "REVIEW"
SEVERITY_UNCLASSIFIED = "UNCLASSIFIED"

# PageRank-per-citation verdicts
VERDICT_GEM = "💎 Hidden Gem (cited by influential papers)"
VERDICT_INFLATION = "🚨 Citation Inflation Suspect"
VERDICT_NORMAL = "✅ Organic Impact (Normal)"


def _author_keys() -> Column:
    """Author identifiers of a paper: author id, or the normalized name when the id is missing."""
    keys = F.transform(F.col("authors"), lambda a: F.coalesce(a["id"], F.lower(F.trim(a["name"]))))
    return F.filter(keys, lambda k: k.isNotNull())


def _author_names() -> Column:
    """Normalized author names of a paper."""
    names = F.transform(F.col("authors"), lambda a: F.lower(F.trim(a["name"])))
    return F.filter(names, lambda n: n.isNotNull() & (n != ""))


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

    def find_reciprocal_cycles(
        self, papers_df: DataFrame | None = None, max_year_gap: int = 1
    ) -> DataFrame:
        """Uncover reciprocal 2-cycles where Paper A cites Paper B and Paper B cites Paper A (A ⟷ B).

        Academic citation networks are approximately Directed Acyclic Graphs (DAGs), but most
        reciprocal pairs on real data are benign (see `classify_reciprocal_cycles`). Pass
        `papers_df` to classify each pair; otherwise `audit_severity` is UNCLASSIFIED.
        """
        pairs = self._reciprocal_pairs().withColumn(
            "cycle_type", F.lit("Reciprocal 2-cycle (A ⟷ B)")
        )
        if papers_df is None:
            return pairs.withColumn("audit_severity", F.lit(SEVERITY_UNCLASSIFIED))
        return self.classify_reciprocal_cycles(pairs, papers_df, max_year_gap=max_year_gap)

    def _reciprocal_pairs(self) -> DataFrame:
        if self.graph is not None and hasattr(self.graph, "find"):
            try:
                motifs = self.graph.find("(a)-[e1]->(b); (b)-[e2]->(a)").filter("a.id < b.id")
                return motifs.select(
                    F.col("a.id").alias("paper_a"),
                    F.col("b.id").alias("paper_b"),
                )
            except Exception:
                pass

        # Native distributed self-join fallback on edges DataFrame
        if self.edges_df is None:
            raise ValueError("Edges DataFrame must be provided to find motifs.")

        e1 = self.edges_df.select(F.col("src").alias("src_a"), F.col("dst").alias("dst_a"))
        e2 = self.edges_df.select(F.col("src").alias("src_b"), F.col("dst").alias("dst_b"))

        return (
            e1.join(
                e2,
                (F.col("src_a") == F.col("dst_b"))
                & (F.col("dst_a") == F.col("src_b"))
                & (F.col("src_a") < F.col("dst_a")),
                "inner",
            )
            .select(F.col("src_a").alias("paper_a"), F.col("dst_a").alias("paper_b"))
            .distinct()
        )

    @staticmethod
    def classify_reciprocal_cycles(
        pairs_df: DataFrame, papers_df: DataFrame, max_year_gap: int = 1
    ) -> DataFrame:
        """Sort reciprocal pairs into benign patterns and the ones worth reviewing.

        - LIKELY DATA ERROR: the papers are more than `max_year_gap` years apart, so the older
          one "cites" a paper published years later (reference linking errors or merged versions).
        - SELF-CITATION: the papers share an author (Part I/II companions, conference and
          journal versions of the same work). Authors match by id or by normalized name: author
          disambiguation sometimes splits one person into several ids, and the same name on two
          papers that cite each other is almost always the same person.
        - REVIEW: contemporaneous papers by different authors; the input to cartel detection.
        """

        def side(suffix: str) -> DataFrame:
            return papers_df.select(
                F.col("id").alias(f"paper_{suffix}"),
                F.col("year").alias(f"year_{suffix}"),
                _author_keys().alias(f"authors_{suffix}"),
                _author_names().alias(f"names_{suffix}"),
            )

        shared_author = (F.size(F.array_intersect("authors_a", "authors_b")) > 0) | (
            F.size(F.array_intersect("names_a", "names_b")) > 0
        )
        return (
            pairs_df.join(side("a"), on="paper_a", how="left")
            .join(side("b"), on="paper_b", how="left")
            .withColumn("year_gap", F.abs(F.col("year_a") - F.col("year_b")))
            .withColumn("shared_author", F.coalesce(shared_author, F.lit(False)))
            .withColumn(
                "audit_severity",
                F.when(F.col("year_gap") > max_year_gap, F.lit(SEVERITY_DATA_ERROR))
                .when(F.col("shared_author"), F.lit(SEVERITY_SELF_CITATION))
                .otherwise(F.lit(SEVERITY_REVIEW)),
            )
            .select(
                "paper_a",
                "paper_b",
                "cycle_type",
                "year_a",
                "year_b",
                "year_gap",
                "shared_author",
                "audit_severity",
            )
        )

    @staticmethod
    def find_citation_cartels(
        classified_df: DataFrame, papers_df: DataFrame, min_pairs: int = 2
    ) -> DataFrame:
        """Author pairs that repeatedly cite each other through REVIEW reciprocal pairs.

        A single reciprocal pair is weak evidence; the same two authors appearing on opposite
        sides of `min_pairs` or more distinct pairs is the citation-cartel pattern. Pairs who
        have co-authored any paper are collaborators (members of one research group publishing
        companion papers) and are dropped.
        """
        authors = papers_df.select("id", F.explode(_author_keys()).alias("author"))
        review = classified_df.filter(F.col("audit_severity") == SEVERITY_REVIEW).select(
            "paper_a", "paper_b"
        )
        candidates = (
            review.join(
                authors.select(F.col("id").alias("paper_a"), F.col("author").alias("author_x")),
                on="paper_a",
            )
            .join(
                authors.select(F.col("id").alias("paper_b"), F.col("author").alias("author_y")),
                on="paper_b",
            )
            .select(
                F.least("author_x", "author_y").alias("author_1"),
                F.greatest("author_x", "author_y").alias("author_2"),
                "paper_a",
                "paper_b",
            )
            .groupBy("author_1", "author_2")
            .agg(F.countDistinct("paper_a", "paper_b").alias("reciprocal_pairs"))
            .filter(F.col("reciprocal_pairs") >= min_pairs)
        )

        # Co-authorship restricted to candidate authors, so papers with hundreds of authors
        # don't expand into all their author pairs
        involved = (
            candidates.select(F.col("author_1").alias("author"))
            .union(candidates.select(F.col("author_2").alias("author")))
            .distinct()
        )
        candidate_authorship = authors.join(involved, on="author", how="left_semi")
        collaborators = (
            candidate_authorship.select("id", F.col("author").alias("author_1"))
            .join(candidate_authorship.select("id", F.col("author").alias("author_2")), on="id")
            .filter(F.col("author_1") < F.col("author_2"))
            .select("author_1", "author_2")
            .distinct()
        )
        return candidates.join(collaborators, on=["author_1", "author_2"], how="left_anti").sort(
            F.col("reciprocal_pairs").desc()
        )

    @staticmethod
    def detect_pagerank_anomalies(
        papers_df: DataFrame,
        pagerank_df: DataFrame,
        anomaly_threshold: float = 3.0,
        smoothing: float = 1.0,
        edges_df: DataFrame | None = None,
        min_citations: int = 10,
        min_cohort_size: int = 100,
        tail_share: float = 0.01,
        min_gem_citations: int = 3,
        min_inflation_year: int | None = 2000,
    ) -> DataFrame:
        """Compare each paper's PageRank with what its citation count predicts.

        Every vertex receives a teleport floor of PageRank regardless of in-links, so only the
        excess above that floor (taken as the minimum observed score) is attributable to
        citations. Within each publication-year cohort:
            Excess          = PageRank - min(PageRank)
            ExcessPerCite   = Excess / (citations + smoothing)
            ExpectedExcess  = (citations + smoothing) * median(ExcessPerCite of cited papers)
            AnomalyRatio    = Excess / ExpectedExcess
        The median, unlike a cohort-wide share, is not pulled up by a few giants (Shannon in the
        1940s cohort), which would make every ordinary paper of their year look deflated.

        `citations` is the in-graph in-degree when `edges_df` is given (consistent with the
        graph PageRank ran on), else the dataset's `n_citation`. Cohorts remove the age bias of
        citation PageRank: rank flows towards older papers, so they would all look anomalous
        against a global baseline. Years with fewer than `min_cohort_size` papers, and papers
        without a year, share one pooled cohort.

        Verdicts take the tails of each cohort (`tail_share`), and the ratio must also clear
        `anomaly_threshold`, so a cohort without real outliers flags nothing:
        - Hidden Gem: top tail, ratio >= threshold, at least `min_gem_citations` citations.
          Cited by few but influential papers (the "scientific gems" of Chen et al., 2007), not
          fraud. The citation floor drops papers whose PageRank comes from a single giant with a
          truncated reference list, common for pre-1990 papers in DBLP.
        - Citation Inflation Suspect: bottom tail, ratio <= 1 / threshold, at least
          `min_citations` citations, published in or after `min_inflation_year`. Citations come
          mostly from low-impact papers, the footprint of citation rings and predatory venues.
          Old papers are left out: they are cited mostly by papers decades younger, whose low
          PageRank says nothing about manipulation. This is weak evidence on its own; reciprocal
          REVIEW pairs and cartels are the stronger signal.
        Papers with no in-links have zero excess and are never flagged.
        """
        if smoothing <= 0:
            raise ValueError("smoothing must be > 0")
        if anomaly_threshold <= 1:
            raise ValueError("anomaly_threshold must be > 1")
        if not 0 < tail_share < 0.5:
            raise ValueError("tail_share must be in (0, 0.5)")

        joined = papers_df.select("id", "title", "venue", "year", "n_citation").join(
            pagerank_df.select(F.col("id"), F.col("global_pagerank")), on="id", how="inner"
        )
        if edges_df is not None:
            in_degree = edges_df.groupBy(F.col("dst").alias("id")).agg(
                F.count("*").alias("citations")
            )
            joined = joined.join(in_degree, on="id", how="left")
        else:
            joined = joined.withColumn("citations", F.col("n_citation"))
        joined = joined.withColumn("citations", F.coalesce(F.col("citations"), F.lit(0)))

        stats = joined.agg(
            F.count("*").alias("n"), F.min("global_pagerank").alias("baseline")
        ).collect()[0]
        if stats["n"] == 0:
            return (
                joined.withColumn("expected_pagerank", F.lit(0.0))
                .withColumn("anomaly_ratio", F.lit(0.0))
                .withColumn("verdict", F.lit(VERDICT_NORMAL))
            )
        baseline = float(stats["baseline"])

        year_sizes = joined.groupBy("year").agg(F.count("*").alias("year_size"))
        excess = F.col("global_pagerank") - F.lit(baseline)
        with_cohort = (
            joined.join(year_sizes, on="year", how="left")
            .withColumn(
                "cohort",
                F.coalesce(F.when(F.col("year_size") >= min_cohort_size, F.col("year")), F.lit(-1)),
            )
            .drop("year_size")
        )
        excess_per_citation = excess / (F.col("citations") + F.lit(smoothing))
        cohort_stats = (
            with_cohort.filter(F.col("citations") > 0)
            .groupBy("cohort")
            .agg(F.percentile_approx(excess_per_citation, 0.5).alias("median_per_citation"))
        )

        # Cohorts without any cited paper have no median: nothing is expected there
        expected_excess = (F.col("citations") + F.lit(smoothing)) * F.coalesce(
            F.col("median_per_citation"), F.lit(0.0)
        )
        scored = (
            with_cohort.join(cohort_stats, on="cohort", how="left")
            .withColumn("expected_pagerank", (F.lit(baseline) + expected_excess).cast("double"))
            .withColumn(
                "anomaly_ratio",
                F.when(expected_excess > 0, excess / expected_excess)
                .otherwise(F.lit(0.0))
                .cast("double"),
            )
            .drop("median_per_citation")
        )

        gem_eligible = F.col("citations") >= min_gem_citations
        inflation_eligible = F.col("citations") >= min_citations
        if min_inflation_year is not None:
            inflation_eligible = inflation_eligible & (F.col("year") >= min_inflation_year)
        cutoffs = scored.groupBy("cohort").agg(
            F.percentile_approx(
                F.when(gem_eligible, F.col("anomaly_ratio")), 1.0 - tail_share
            ).alias("gem_cutoff"),
            F.percentile_approx(
                F.when(inflation_eligible, F.col("anomaly_ratio")), tail_share
            ).alias("inflation_cutoff"),
        )

        return (
            scored.join(cutoffs, on="cohort", how="left")
            .withColumn(
                "verdict",
                F.when(
                    gem_eligible
                    & (F.col("anomaly_ratio") >= F.col("gem_cutoff"))
                    & (F.col("anomaly_ratio") >= anomaly_threshold),
                    F.lit(VERDICT_GEM),
                )
                .when(
                    inflation_eligible
                    & (F.col("anomaly_ratio") <= F.col("inflation_cutoff"))
                    & (F.col("anomaly_ratio") <= 1.0 / anomaly_threshold),
                    F.lit(VERDICT_INFLATION),
                )
                .otherwise(F.lit(VERDICT_NORMAL)),
            )
            .drop("gem_cutoff", "inflation_cutoff")
        )
