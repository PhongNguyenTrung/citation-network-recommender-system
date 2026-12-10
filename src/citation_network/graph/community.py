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
            # Each node votes for its current label alongside its neighbors. Without that vote
            # synchronous updates oscillate on bipartite structures: the two ends of an edge,
            # or a hub and the leaves that only cite it, swap labels every iteration and never
            # end up in the same community.
            votes = (
                undirected_edges.join(labels.withColumnRenamed("id", "src"), on="src", how="inner")
                .select(F.col("dst").alias("id"), F.col("community"))
                .unionByName(labels.select("id", "community"))
                .groupBy("id", "community")
                .agg(F.count("*").alias("count"))
            )

            # Pick most frequent label for each node (tie-break with min)
            w = F.row_number().over(
                Window.partitionBy("id").orderBy(F.col("count").desc(), F.col("community").asc())
            )
            labels = votes.withColumn("rn", w).filter(F.col("rn") == 1).select("id", "community")
            labels = ckpt.maybe_checkpoint(labels, iteration, "labels")

        return labels.unionByName(isolated)

    @staticmethod
    def compute_bridge_density(
        communities_df: DataFrame,
        edges_df: DataFrame,
        min_community_size: int = 1000,
    ) -> DataFrame:
        """Compare citation bridges between communities with the number expected by chance.

        The volume of a community is the number of citation endpoints inside it. With E edges,
        a degree-preserving random rewiring (configuration model) places about
        vol(A) * vol(B) / (2E) edges between A and B, so `bridge_ratio` = observed / expected
        below 1 means the two communities cite each other less than their activity predicts.
        Raw density, bridges / (size_a * size_b), only ranks the largest pairs first.

        Every pair of communities with at least `min_community_size` papers is returned,
        including pairs with no bridge at all (the strongest gaps). The number of pairs is at
        most (papers / min_community_size)^2 / 2, so keep the threshold high on real data.
        """
        sizes = communities_df.groupBy("community").agg(F.count("*").alias("size"))
        labeled = (
            edges_df.select("src", "dst")
            .join(
                communities_df.select(F.col("id").alias("src"), F.col("community").alias("c_src")),
                on="src",
            )
            .join(
                communities_df.select(F.col("id").alias("dst"), F.col("community").alias("c_dst")),
                on="dst",
            )
        )
        total_edges = max(labeled.count(), 1)

        volumes = (
            labeled.select(F.col("c_src").alias("community"))
            .unionAll(labeled.select(F.col("c_dst").alias("community")))
            .groupBy("community")
            .agg(F.count("*").alias("volume"))
        )
        nodes = (
            sizes.filter(F.col("size") >= min_community_size)
            .join(volumes, on="community", how="left")
            .fillna(0, subset=["volume"])
        )

        # Standardize pair order so (A, B) and (B, A) are grouped together
        bridges = (
            labeled.filter(F.col("c_src") != F.col("c_dst"))
            .select(
                F.least("c_src", "c_dst").alias("comm_a"),
                F.greatest("c_src", "c_dst").alias("comm_b"),
            )
            .groupBy("comm_a", "comm_b")
            .agg(F.count("*").alias("bridge_citations"))
        )

        def side(suffix: str) -> DataFrame:
            return nodes.select(
                F.col("community").alias(f"comm_{suffix}"),
                F.col("size").alias(f"size_{suffix}"),
                F.col("volume").alias(f"volume_{suffix}"),
            )

        expected = F.col("volume_a").cast("double") * F.col("volume_b") / F.lit(2.0 * total_edges)
        return (
            side("a")
            .crossJoin(side("b"))
            .filter(F.col("comm_a") < F.col("comm_b"))
            .join(bridges, on=["comm_a", "comm_b"], how="left")
            .fillna(0, subset=["bridge_citations"])
            .withColumn(
                "bridge_density",
                F.col("bridge_citations") / (F.col("size_a").cast("double") * F.col("size_b")),
            )
            .withColumn("expected_bridges", expected)
            .withColumn(
                "bridge_ratio",
                F.when(expected > 0, F.col("bridge_citations") / expected).cast("double"),
            )
            .sort(F.col("bridge_ratio").asc(), F.col("expected_bridges").desc())
        )

    @staticmethod
    def community_topics(
        communities_df: DataFrame,
        papers_df: DataFrame,
        top_k: int = 10,
        generic_share: float = 0.5,
    ) -> DataFrame:
        """Top fields of study (`fos`) of each community, ranked by summed fos weight.

        `idf` = ln(communities / communities with the topic in their top `top_k`) measures how
        specific a topic is: broad fields such as "Mathematics" or "Algorithm" sit in many
        communities and weigh little. Topics in the top `top_k` of at least `generic_share` of
        the communities (e.g. "Computer science" in DBLP) are dropped altogether.
        """
        fos = papers_df.select("id", F.explode("fos").alias("f")).select(
            "id",
            F.col("f.name").alias("topic"),
            F.coalesce(F.col("f.w"), F.lit(1.0)).alias("w"),
        )
        rank = F.row_number().over(
            Window.partitionBy("community").orderBy(F.col("weight").desc(), F.col("topic").asc())
        )
        ranked = (
            communities_df.join(fos.filter(F.col("topic").isNotNull()), on="id")
            .groupBy("community", "topic")
            .agg(F.sum("w").alias("weight"))
            .withColumn("topic_rank", rank)
            .filter(F.col("topic_rank") <= top_k)
        )

        n_communities = ranked.select("community").distinct().count()
        topic_counts = ranked.groupBy("topic").agg(F.count("*").alias("n"))
        with_idf = ranked.join(
            topic_counts.select(
                "topic", F.log(F.lit(float(max(n_communities, 1))) / F.col("n")).alias("idf")
            ),
            on="topic",
        )
        # Generic topics only matter when there are several communities to compare
        if n_communities < 2:
            return with_idf
        generic = topic_counts.filter(F.col("n") >= generic_share * n_communities)
        return with_idf.join(generic, on="topic", how="left_anti")

    @staticmethod
    def community_profiles(
        communities_df: DataFrame, papers_df: DataFrame, top_venues: int = 3
    ) -> DataFrame:
        """Median publication year and most frequent venues of each community.

        Lets a reader tell a research gap (same years, different venues) from two eras of one
        field, or one field split by LPA (same venues). Filter `communities_df` first on large
        graphs.
        """
        members = communities_df.join(papers_df.select("id", "year", "venue"), on="id")
        years = members.groupBy("community").agg(
            F.percentile_approx("year", 0.5).alias("median_year")
        )
        venue_rank = F.row_number().over(
            Window.partitionBy("community").orderBy(F.col("n").desc(), F.col("venue").asc())
        )
        venues = (
            members.filter(F.col("venue") != "Unknown")
            .groupBy("community", "venue")
            .agg(F.count("*").alias("n"))
            .withColumn("venue_rank", venue_rank)
            .filter(F.col("venue_rank") <= top_venues)
            .groupBy("community")
            .agg(
                F.transform(
                    F.array_sort(F.collect_list(F.struct("venue_rank", "venue"))),
                    lambda v: v["venue"],
                ).alias("top_venues")
            )
        )
        return years.join(venues, on="community", how="left")

    @staticmethod
    def find_research_gaps(
        communities_df: DataFrame,
        edges_df: DataFrame,
        papers_df: DataFrame,
        min_community_size: int = 1000,
        top_k: int = 10,
        min_shared_topics: int = 2,
        generic_share: float = 0.5,
        min_expected_bridges: float = 10.0,
    ) -> DataFrame:
        """Pairs of topically related communities that cite each other less than expected.

        Unrelated fields rarely cite each other, which is no gap. A research gap is a pair of
        communities sharing at least `min_shared_topics` of their top fields of study while
        citing each other less than expected (`bridge_ratio` < 1).

        - `topic_similarity`: IDF-weighted Jaccard of the two topic sets, so sharing specific
          fields counts far more than sharing broad ones.
        - `min_expected_bridges`: with few expected bridges, observing none is not evidence of
          a gap (P(0 | 2.7 expected) is about 7%), so such pairs are dropped.
        - `gap_score` = topic_similarity * (1 - bridge_ratio), the sort key.
        `top_k` and `generic_share` are passed to `community_topics`.
        """
        bridges = CommunityDetector.compute_bridge_density(
            communities_df, edges_df, min_community_size=min_community_size
        ).filter(
            (F.col("expected_bridges") >= min_expected_bridges) & (F.col("bridge_ratio") < 1.0)
        )
        large = (
            communities_df.groupBy("community")
            .agg(F.count("*").alias("size"))
            .filter(F.col("size") >= min_community_size)
        )
        topics = CommunityDetector.community_topics(
            communities_df.join(large, on="community", how="left_semi"),
            papers_df,
            top_k=top_k,
            generic_share=generic_share,
        ).select("community", "topic", "idf")
        topic_mass = topics.groupBy("community").agg(F.sum("idf").alias("mass"))

        union_mass = F.col("mass_a") + F.col("mass_b") - F.col("shared_mass")
        shared = (
            topics.select(F.col("community").alias("comm_a"), "topic", "idf")
            .join(topics.select(F.col("community").alias("comm_b"), "topic"), on="topic")
            .filter(F.col("comm_a") < F.col("comm_b"))
            .groupBy("comm_a", "comm_b")
            .agg(
                F.count("*").alias("shared_topics"),
                F.sum("idf").alias("shared_mass"),
                F.array_sort(F.collect_list("topic")).alias("shared_topic_names"),
            )
            .filter(F.col("shared_topics") >= min_shared_topics)
            .join(
                topic_mass.select(
                    F.col("community").alias("comm_a"), F.col("mass").alias("mass_a")
                ),
                on="comm_a",
            )
            .join(
                topic_mass.select(
                    F.col("community").alias("comm_b"), F.col("mass").alias("mass_b")
                ),
                on="comm_b",
            )
            .withColumn(
                "topic_similarity",
                F.when(union_mass > 0, F.col("shared_mass") / union_mass).otherwise(F.lit(0.0)),
            )
            .drop("shared_mass", "mass_a", "mass_b")
        )

        return (
            bridges.join(shared, on=["comm_a", "comm_b"], how="inner")
            .withColumn("gap_score", F.col("topic_similarity") * (1.0 - F.col("bridge_ratio")))
            .sort(F.col("gap_score").desc(), F.col("expected_bridges").desc())
        )
