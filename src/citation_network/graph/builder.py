"""Graph construction for citation network using GraphFrames / Spark."""

from typing import Any

from pyspark.sql import DataFrame


class CitationGraphBuilder:
    """Constructs graph structures from papers (vertices) and citations (edges)."""

    def __init__(self, vertices_df: DataFrame, edges_df: DataFrame):
        cols = set(vertices_df.columns)
        select_cols = ["id"]
        for extra in ["title", "venue", "year", "n_citation"]:
            if extra in cols:
                select_cols.append(extra)

        self.vertices_df = vertices_df.select(*select_cols).distinct()
        self.edges_df = edges_df.select("src", "dst").distinct()

    @staticmethod
    def is_graphframes_available() -> bool:
        """Check if GraphFrames library is importable."""
        try:
            import graphframes  # noqa: F401

            return True
        except ImportError:
            return False

    def build_graphframe(self) -> Any:
        """Instantiate a GraphFrame object with complete vertex attributes."""
        try:
            from graphframes import GraphFrame

            # Ensure all edge endpoints exist in vertices to prevent orphan errors
            edge_ids = (
                self.edges_df.select(self.edges_df.src.alias("id"))
                .union(self.edges_df.select(self.edges_df.dst.alias("id")))
                .distinct()
            )
            complete_vertices = (
                self.vertices_df.select("id")
                .union(edge_ids)
                .distinct()
                .join(self.vertices_df, on="id", how="left")
            )
            return GraphFrame(complete_vertices, self.edges_df)
        except ImportError as err:
            raise ImportError(
                "GraphFrames is not installed or Spark package is missing. "
                "Ensure graphframes package is loaded into SparkSession."
            ) from err
