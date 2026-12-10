"""PageRank analytics: Global influence, Multi-seed Personalized PageRank, and validation metrics."""

import math
from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame
from pyspark.sql.window import Window

from citation_network.utils.checkpoint import LineageCheckpointer


class PageRankAnalyzer:
    """Executes Global PageRank and Personalized PageRank on citation graphs with native PySpark fallback.

    Set `checkpoint_dir` (e.g. a Unity Catalog Volume path on Databricks) when running the native
    engine on large graphs: ranks are materialized every `checkpoint_interval` iterations to keep
    the query plan from growing with each iteration.
    """

    def __init__(
        self,
        graph: Any = None,
        vertices_df: DataFrame | None = None,
        edges_df: DataFrame | None = None,
        reset_prob: float = 0.15,
        tol: float = 0.01,
        checkpoint_dir: str | None = None,
        checkpoint_interval: int = 5,
    ):
        self.graph = graph
        self.reset_prob = reset_prob
        self.tol = tol
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_interval = checkpoint_interval

        if graph is not None and hasattr(graph, "vertices") and hasattr(graph, "edges"):
            self.vertices_df = graph.vertices
            self.edges_df = graph.edges
        else:
            self.vertices_df = vertices_df
            self.edges_df = edges_df

    def run_global_pagerank(self, max_iter: int = 20) -> DataFrame:
        """Computes global PageRank score for each paper node.

        Uses GraphFrames if available, otherwise executes distributed power iteration.
        Both engines run exactly `max_iter` iterations; `tol` is not used, because GraphFrames
        accepts only one of `maxIter` and `tol` and a fixed count keeps the engines comparable.
        """
        if self.graph is not None and hasattr(self.graph, "pageRank"):
            results = self.graph.pageRank(resetProbability=self.reset_prob, maxIter=max_iter)
            return results.vertices.select(
                F.col("id"),
                F.col("pagerank").alias("global_pagerank"),
            )

        # Native distributed PySpark power iteration fallback
        return self._run_native_pagerank(max_iter=max_iter, seed_paper_ids=None).withColumnRenamed(
            "score", "global_pagerank"
        )

    def run_personalized_pagerank(
        self,
        seed_paper_ids: list[str],
        max_iter: int = 15,
        weights: list[float] | None = None,
        direction: str = "both",
    ) -> DataFrame:
        """Personalized PageRank biased towards seed papers a researcher has read or cited.

        Supports multi-seed personalization by aggregating individual seed walk distributions.

        `direction="out"` walks along references only, like global PageRank. A walk from an old
        or foundational seed then dies quickly: its references mostly lie outside the dataset,
        so almost every paper scores 0. `direction="both"` (default) also walks from a paper to
        the papers citing it, reaching follow-up work, which is what a reader wants next.
        GraphFrames PageRank is directed, so "both" always runs the native engine.
        """
        if direction not in ("out", "both"):
            raise ValueError('direction must be "out" or "both"')
        if not seed_paper_ids:
            return self.run_global_pagerank(max_iter=max_iter).withColumnRenamed(
                "global_pagerank", "ppr_score"
            )

        seed_weights = self._normalize_seed_weights(seed_paper_ids, weights)

        use_graphframes = (
            direction == "out" and self.graph is not None and hasattr(self.graph, "pageRank")
        )

        if use_graphframes:
            # PPR is linear in the teleport vector, so a multi-seed walk is the weighted sum
            # of one single-source walk per seed.
            per_seed = [
                self.graph.pageRank(
                    resetProbability=self.reset_prob,
                    maxIter=max_iter,
                    sourceId=seed_id,
                ).vertices.select(
                    F.col("id"),
                    (F.col("pagerank") * F.lit(weight)).alias("ppr_score"),
                )
                for seed_id, weight in seed_weights.items()
            ]
            combined = per_seed[0]
            for single in per_seed[1:]:
                combined = combined.unionByName(single)
            if len(per_seed) == 1:
                return combined
            return combined.groupBy("id").agg(F.sum("ppr_score").alias("ppr_score"))

        # Native distributed PySpark multi-seed power iteration
        return self._run_native_pagerank(
            max_iter=max_iter,
            seed_paper_ids=list(seed_weights),
            weights=list(seed_weights.values()),
            undirected=direction == "both",
        ).withColumnRenamed("score", "ppr_score")

    @staticmethod
    def _normalize_seed_weights(
        seed_paper_ids: list[str], weights: list[float] | None
    ) -> dict[str, float]:
        """Maps each distinct seed to its share of the teleport mass (shares sum to 1).

        Weights of a seed listed twice are added up. Missing, mismatched or non-positive
        weights fall back to one share per listed seed.
        """
        num_seeds = len(seed_paper_ids)
        if weights is None or len(weights) != num_seeds or sum(weights) <= 0:
            weights = [1.0] * num_seeds
        total = float(sum(weights))
        seed_weights: dict[str, float] = {}
        for seed_id, weight in zip(seed_paper_ids, weights, strict=True):
            seed_weights[seed_id] = seed_weights.get(seed_id, 0.0) + weight / total
        return seed_weights

    def _run_native_pagerank(
        self,
        max_iter: int = 15,
        seed_paper_ids: list[str] | None = None,
        weights: list[float] | None = None,
        undirected: bool = False,
    ) -> DataFrame:
        """Pure Spark SQL distributed PageRank algorithm using power iteration.

        Ensures 100% functionality on environments without the GraphFrames JAR.
        `undirected=True` lets the walk follow citations in both directions.

        Each iteration computes PR(v) = (1 - d) * t(v) + d * sum_{(u,v) in E} PR(u) / k_out(u),
        where t is uniform (global) or the seed distribution (personalized). Rank held by
        vertices without out-edges is not redistributed, so scores sum to at most 1; rankings
        are unaffected for global PageRank and downstream code only uses ratios and ranks.
        """
        if self.vertices_df is None or self.edges_df is None:
            raise ValueError("Vertices and edges DataFrames must be provided for native PageRank.")

        v_df = self.vertices_df.select("id").distinct()
        e_df = self.edges_df.select("src", "dst")
        if undirected:
            e_df = e_df.union(e_df.select(F.col("dst").alias("src"), F.col("src").alias("dst")))
        e_df = e_df.distinct()

        n_vertices = v_df.count()
        if n_vertices == 0:
            return v_df.withColumn("score", F.lit(0.0))

        damping = 1.0 - self.reset_prob

        # Out-degree for each source vertex
        out_degrees = (
            e_df.groupBy("src")
            .agg(F.count("dst").alias("out_degree"))
            .filter(F.col("out_degree") > 0)
        )

        edges_with_out = e_df.join(out_degrees, on="src", how="inner")

        # Setup teleportation / personalization vector
        if seed_paper_ids:
            seed_dict = self._normalize_seed_weights(seed_paper_ids, weights)
            seed_map = F.create_map([F.lit(x) for item in seed_dict.items() for x in item])
            raw_teleport = v_df.withColumn(
                "teleport", F.coalesce(seed_map[F.col("id")], F.lit(0.0)).cast("double")
            )

            # Seeds absent from the graph would take their share of the teleport mass with
            # them; the mass is spread over the seeds that are present instead. With no seed
            # present every score stays 0.
            teleport_df = raw_teleport.crossJoin(
                raw_teleport.agg(F.sum("teleport").alias("teleport_total"))
            ).select(
                "id",
                F.when(F.col("teleport_total") > 0, F.col("teleport") / F.col("teleport_total"))
                .otherwise(F.lit(0.0))
                .alias("teleport"),
            )
        else:
            base_val = 1.0 / n_vertices
            teleport_df = v_df.withColumn("teleport", F.lit(base_val).cast("double"))

        # Loop-invariant inputs are materialized once so each iteration doesn't recompute them
        ckpt = LineageCheckpointer(self.checkpoint_dir, "pagerank", self.checkpoint_interval)
        edges_with_out = ckpt.materialize(edges_with_out, "edges")
        teleport_df = ckpt.materialize(teleport_df, "teleport")

        # Initialize ranks
        ranks = teleport_df.select("id", F.col("teleport").alias("score"))

        # Power iteration
        for iteration in range(1, max_iter + 1):
            # Contributions from in-neighbors: rank(u) / out_degree(u)
            contributions = (
                edges_with_out.join(ranks.withColumnRenamed("id", "src"), on="src", how="inner")
                .select(
                    F.col("dst").alias("id"),
                    (F.col("score") / F.col("out_degree")).alias("contrib"),
                )
                .groupBy("id")
                .agg(F.sum("contrib").alias("incoming"))
            )

            # Updated rank = (1 - d) * teleport + d * incoming
            ranks = (
                teleport_df.join(contributions, on="id", how="left")
                .fillna({"incoming": 0.0})
                .select(
                    "id",
                    (
                        (F.lit(1.0 - damping) * F.col("teleport"))
                        + (F.lit(damping) * F.col("incoming"))
                    ).alias("score"),
                )
            )
            ranks = ckpt.maybe_checkpoint(ranks, iteration, "ranks")

        return ranks


def compute_spearman_correlation(df: DataFrame, col1: str, col2: str) -> float:
    """Computes Spearman's rank correlation coefficient between two numeric columns.

    Measures monotonic relationship between graph PageRank prestige and raw citation count.

    Tied values receive their average rank and r_s is the Pearson correlation of the ranks,
    which stays exact under ties (citation counts are heavily tied, e.g. many papers at 0).
    The shortcut r_s = 1 - 6 * sum(d_i^2) / (n * (n^2 - 1)) is only valid without ties.
    Returns 0.0 when fewer than two rows remain or either column is constant.
    """
    ranked_df = df.select(
        F.col(col1).cast("double").alias("x"),
        F.col(col2).cast("double").alias("y"),
    ).filter(F.col("x").isNotNull() & F.col("y").isNotNull() & ~F.isnan("x") & ~F.isnan("y"))

    # rank() is the lowest position of a tie group; shifting by half the group size gives the
    # average rank. The global ordering window runs in a single partition, so only the two
    # numeric columns are carried through it.
    for c in ("x", "y"):
        ranked_df = ranked_df.withColumn(
            f"rank_{c}",
            F.rank().over(Window.orderBy(c)) + (F.count("*").over(Window.partitionBy(c)) - 1) / 2.0,
        )

    row = ranked_df.agg(
        F.count("*").alias("n"),
        F.corr("rank_x", "rank_y").alias("r"),
    ).collect()[0]
    if row["n"] <= 1 or row["r"] is None or math.isnan(row["r"]):
        return 0.0
    return round(float(row["r"]), 4)
