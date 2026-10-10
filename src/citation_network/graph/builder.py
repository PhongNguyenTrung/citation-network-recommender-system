"""Graph construction for citation network using GraphFrames / Spark."""

from typing import Any

from pyspark.sql import DataFrame


class CitationGraphBuilder:
    """Constructs graph structures from papers (vertices) and citations (edges)."""

    def __init__(self, vertices_df: DataFrame, edges_df: DataFrame):
        self.vertices_df = vertices_df.select("id").distinct()
        self.edges_df = edges_df.select("src", "dst").distinct()

    def build_graphframe(self) -> Any:
        """Instantiate a GraphFrame object."""
        try:
            from graphframes import GraphFrame

            # Ensure all edge endpoints exist in vertices to prevent orphan errors
            all_ids = (
                self.edges_df.select(self.edges_df.src.alias("id"))
                .union(self.edges_df.select(self.edges_df.dst.alias("id")))
                .union(self.vertices_df)
                .distinct()
            )
            return GraphFrame(all_ids, self.edges_df)
        except ImportError as err:
            raise ImportError(
                "GraphFrames is not installed or Spark package is missing. "
                "Ensure graphframes package is loaded into SparkSession."
            ) from err
