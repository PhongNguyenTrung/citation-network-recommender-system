"""Community detection analytics using Label Propagation Algorithm (LPA).

Segments the citation network into thematic clusters and computes cross-community
bridge densities for identifying interdisciplinary research gaps (Feature 2).
"""

from typing import Any

import pyspark.sql.functions as F
from pyspark.sql import DataFrame
from pyspark.sql.window import Window

from citation_network.utils.checkpoint import LineageCheckpointer


class CommunityDetector:
    """Executes Label Propagation Algorithm (LPA) for community discovery.

    Set `checkpoint_dir` when running the native engine on large graphs to materialize labels
    every `checkpoint_interval` iterations (see `LineageCheckpointer`).
    """

    def __init__(
        self,
        graph: Any = None,
        vertices_df: DataFrame | None = None,
        edges_df: DataFrame | None = None,
        checkpoint_dir: str | None = None,
        checkpoint_interval: int = 5,
    ):
        self.graph = graph
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_interval = checkpoint_interval
        if graph is not None and hasattr(graph, "vertices") and hasattr(graph, "edges"):
            self.vertices_df = graph.vertices
            self.edges_df = graph.edges
        else:
            self.vertices_df = vertices_df
            self.edges_df = edges_df

    def run_lpa(self, max_iter: int = 5) -> DataFrame:
        """Run Label Propagation Algorithm to detect modular research communities."""
        if self.graph is not None and hasattr(self.graph, "labelPropagation"):
            res = self.graph.labelPropagation(maxIter=max_iter)
            return res.select(
                F.col("id"),
                F.col("label").alias("community"),
            )

        # Native LPA fallback using PySpark SQL
        return self._run_native_lpa(max_iter=max_iter)

    def _run_native_lpa(self, max_iter: int = 5) -> DataFrame:
        """Native distributed LPA on undirected projection of edges."""
        if self.vertices_df is None or self.edges_df is None:
            raise ValueError("Vertices and edges DataFrames must be provided for native LPA.")

        v_df = self.vertices_df.select("id").distinct()
        e_df = self.edges_df.select("src", "dst").distinct()

        # Undirected edges
        undirected_edges = e_df.union(
            e_df.select(F.col("dst").alias("src"), F.col("src").alias("dst"))
        ).distinct()

        ckpt = LineageCheckpointer(self.checkpoint_dir, "lpa", self.checkpoint_interval)
        undirected_edges = ckpt.materialize(undirected_edges, "edges")

        # Isolated vertices receive no neighbor labels and would vanish after the first
        # iteration; they keep their own id as community and are added back at the end.
        connected_ids = undirected_edges.select(F.col("src").alias("id")).distinct()
        isolated = v_df.join(connected_ids, on="id", how="left_anti").withColumn(
            "community", F.col("id")
        )

        # Initial label = node's own id
        labels = v_df.join(connected_ids, on="id", how="left_semi").withColumn(
            "community", F.col("id")
        )

        for iteration in range(1, max_iter + 1):
            # Propagate neighbor labels
            neighbor_labels = (
                undirected_edges.join(labels.withColumnRenamed("id", "src"), on="src", how="inner")
                .select(F.col("dst").alias("id"), F.col("community"))
                .groupBy("id", "community")
                .agg(F.count("*").alias("count"))
            )

            # Pick most frequent label for each node (tie-break with min)
            w = F.row_number().over(
                Window.partitionBy("id").orderBy(F.col("count").desc(), F.col("community").asc())
            )
            labels = (
                neighbor_labels.withColumn("rn", w)
                .filter(F.col("rn") == 1)
                .select("id", "community")
            )
            labels = ckpt.maybe_checkpoint(labels, iteration, "labels")

        return labels.unionByName(isolated)

    @staticmethod
    def compute_bridge_density(
        communities_df: DataFrame,
        edges_df: DataFrame,
    ) -> DataFrame:
        """Compute citation bridge counts and density between thematic communities.

        Identifies community pairs with high potential but sparse bridge connectivity.
        """
        # Join edges with communities of src and dst
        c_src = communities_df.withColumnRenamed("id", "src").withColumnRenamed(
            "community", "comm_src"
        )
        c_dst = communities_df.withColumnRenamed("id", "dst").withColumnRenamed(
            "community", "comm_dst"
        )

        edges_with_comm = (
            edges_df.join(c_src, on="src", how="inner")
            .join(c_dst, on="dst", how="inner")
            .filter(F.col("comm_src") != F.col("comm_dst"))
        )

        # Standardize pair order so (A, B) and (B, A) are grouped together
        ordered_pairs = edges_with_comm.withColumn(
            "comm_a",
            F.when(F.col("comm_src") < F.col("comm_dst"), F.col("comm_src")).otherwise(
                F.col("comm_dst")
            ),
        ).withColumn(
            "comm_b",
            F.when(F.col("comm_src") < F.col("comm_dst"), F.col("comm_dst")).otherwise(
                F.col("comm_src")
            ),
        )

        # Community sizes
        comm_sizes = communities_df.groupBy("community").agg(F.count("id").alias("size"))

        bridges = (
            ordered_pairs.groupBy("comm_a", "comm_b")
            .agg(F.count("*").alias("bridge_citations"))
            .join(
                comm_sizes.withColumnRenamed("community", "comm_a").withColumnRenamed(
                    "size", "size_a"
                ),
                on="comm_a",
            )
            .join(
                comm_sizes.withColumnRenamed("community", "comm_b").withColumnRenamed(
                    "size", "size_b"
                ),
                on="comm_b",
            )
            .withColumn(
                "bridge_density",
                F.col("bridge_citations") / (F.col("size_a") * F.col("size_b")),
            )
            .sort(F.col("bridge_density").asc())
        )

        return bridges
