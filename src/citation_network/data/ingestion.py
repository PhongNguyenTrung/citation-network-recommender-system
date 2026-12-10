"""Ingestion and transformation pipeline for academic citation datasets.

Handles schema enforcement, graph edge sanitization, Snappy-compressed Parquet export,
and implicit user-item interaction matrix generation for Spark MLlib ALS.
"""

import json
import re

import pyspark.sql.functions as F
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql.window import Window

from .schemas import get_paper_schema

# Array brackets / separating commas around a one-record-per-line JSON array element
_ARRAY_DELIMITERS = r"^[\[,\s]+|[\],\s]+$"

# Placeholder years in the source data, stamped by DBLP v12 on records whose real year is
# unknown: 1899 on ~1,260 records (AFIPS proceedings from the 1960s-70s, books from the 1990s)
# and 1800 on 3 modern papers (e.g. GDCC, a 1990s parallel logic programming language).
_PLACEHOLDER_YEARS = [1800, 1899]


def author_user_id(author: Column) -> Column:
    """User id of an author struct for ALS: the trimmed author id, else the normalized name.

    DBLP v12 leaves some author ids empty; those authors are keyed by their lowercased name.
    Training interactions and evaluation ground truth must use this same rule, or one author
    ends up with two ids.
    """
    author_id = F.trim(author.getField("id"))
    return F.coalesce(
        F.when(author_id != "", author_id),
        F.lower(F.trim(author.getField("name"))),
    )


class DataIngestionPipeline:
    """Reads raw JSON records and transforms them into normalized papers and citation edges DataFrames."""

    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.schema = get_paper_schema()

    def load_raw_papers(self, file_path: str, multiline: bool | None = None) -> DataFrame:
        """Load JSON records using explicit schema to avoid expensive schema inference.

        Supports two layouts:
        - One record per line: JSON Lines, or the AMiner/Kaggle DBLP dump where each record
          sits on its own line inside `[` ... `]` with leading commas. Read as text and parsed
          with `from_json`, so Spark splits the file across tasks. A multiLine JSON read is
          handled by a single task, which cannot hold a multi-gigabyte dump in memory.
        - Records spanning several lines (pretty-printed sample files): read with multiLine.

        `multiline=None` detects the layout from the first lines of the file.
        """
        if multiline is None:
            multiline = not self._is_line_delimited(file_path)

        if multiline:
            return self.spark.read.schema(self.schema).option("multiline", "true").json(file_path)

        record = F.regexp_replace(F.trim(F.col("value")), _ARRAY_DELIMITERS, "")
        return (
            self.spark.read.text(file_path)
            .select(record.alias("value"))
            .filter(F.col("value").startswith("{"))
            .select(F.from_json("value", self.schema).alias("record"))
            .filter(F.col("record").isNotNull())
            .select("record.*")
        )

    def _is_line_delimited(self, file_path: str, sample_lines: int = 20) -> bool:
        """True if one of the first lines holds a complete paper record on its own.

        Requiring `id` and `title` avoids mistaking a nested object (e.g. one author) that a
        pretty-printed file happens to put on its own line for a whole record.
        """
        for row in self.spark.read.text(file_path).limit(sample_lines).collect():
            candidate = re.sub(_ARRAY_DELIMITERS, "", row.value.strip())
            if not candidate.startswith("{"):
                continue
            try:
                parsed = json.loads(candidate)
            except ValueError:
                continue
            if isinstance(parsed, dict) and "id" in parsed and "title" in parsed:
                return True
        return False

    def extract_papers_df(self, raw_df: DataFrame) -> DataFrame:
        """Extract and clean paper attributes with standardized defaults."""
        # DBLP v12+ stores venue as {"raw": ..., "id": ...}; a StringType schema keeps that
        # object as JSON text, so unwrap `raw`. Plain string venues pass through unchanged.
        venue = F.trim(
            F.when(
                F.col("venue").startswith("{"), F.get_json_object(F.col("venue"), "$.raw")
            ).otherwise(F.col("venue"))
        )
        return raw_df.select(
            F.col("id").alias("id"),
            F.coalesce(F.col("title"), F.lit("Untitled")).alias("title"),
            F.when(venue != "", venue).otherwise(F.lit("Unknown")).alias("venue"),
            # Missing/invalid/placeholder years stay null: a sentinel breaks recency scores,
            # temporal splits and citation-lag statistics, while null is skipped by aggregations
            F.when(
                (F.col("year") > 0) & ~F.col("year").isin(_PLACEHOLDER_YEARS), F.col("year")
            ).alias("year"),
            F.coalesce(F.col("n_citation"), F.lit(0)).alias("n_citation"),
            F.col("authors"),
            F.col("keywords"),
            F.col("fos"),
        ).filter(F.col("id").isNotNull())

    def extract_citations_df(self, raw_df: DataFrame) -> DataFrame:
        """Flatten references into directed citation edges: paper_from (src) -> paper_to (dst)."""
        return (
            raw_df.filter(F.col("references").isNotNull())
            .select(
                F.col("id").alias("src"),
                F.explode("references").alias("dst"),
            )
            .filter(F.col("dst").isNotNull() & (F.col("src") != F.col("dst")))
            .distinct()
        )

    def clean_citations_df(self, citations_df: DataFrame, papers_df: DataFrame) -> DataFrame:
        """Filter out self-citations and dead/dangling edges referencing non-existent papers.

        Ensures that both `src` and `dst` vertices exist in `papers_df`, preventing
        orphaned edges and vertex lookup failures in GraphFrames algorithms.
        """
        valid_ids = papers_df.select(F.col("id").alias("valid_id")).distinct()

        return (
            citations_df.filter(F.col("src") != F.col("dst"))
            .join(valid_ids, citations_df.src == valid_ids.valid_id, "inner")
            .drop("valid_id")
            .join(valid_ids, citations_df.dst == valid_ids.valid_id, "inner")
            .drop("valid_id")
            .distinct()
        )

    def save_as_parquet(
        self,
        df: DataFrame,
        output_path: str,
        partition_by: list[str] | None = None,
        mode: str = "overwrite",
    ) -> None:
        """Save DataFrame as optimized Snappy-compressed Parquet files."""
        writer = df.write.mode(mode).option("compression", "snappy")
        if partition_by:
            writer = writer.partitionBy(*partition_by)
        writer.parquet(output_path)

    def load_parquet(self, path: str) -> DataFrame:
        """Load DataFrame from Parquet directory."""
        return self.spark.read.parquet(path)

    def create_interactions_df(
        self,
        papers_df: DataFrame,
        citations_df: DataFrame,
        min_user_interactions: int = 1,
        min_item_interactions: int = 1,
    ) -> DataFrame:
        """Construct implicit feedback interaction matrix for MLlib ALS collaborative filtering.

        Derives user-item pairs (author_id -> cited_paper_id) where a citation acts as
        an implicit preference signal. Falls back to paper_src -> paper_dst if author metadata is missing.
        Optionally filters out sparse users/items below ``min_user_interactions`` / ``min_item_interactions``
        so the trained ALS model stays within Databricks Serverless memory limits (100 MB).
        Maps string identifiers into dense integer indices (`user_idx`, `item_idx`) required by Spark ALS.
        """
        # 1. Trích xuất tác giả từ papers_df nếu có
        authors_exploded = (
            papers_df.filter(F.col("authors").isNotNull() & (F.size(F.col("authors")) > 0))
            .select(
                F.col("id").alias("src_paper"),
                F.explode("authors").alias("author_struct"),
            )
            .select(
                F.col("src_paper"),
                author_user_id(F.col("author_struct")).alias("user_id"),
            )
            .filter(F.col("user_id").isNotNull() & (F.col("user_id") != ""))
        )

        has_authors = authors_exploded.limit(1).count() > 0

        if has_authors:
            # Liên kết tác giả -> bài báo họ trích dẫn
            raw_interactions = (
                authors_exploded.join(
                    citations_df, authors_exploded.src_paper == citations_df.src, "inner"
                )
                .select(
                    F.col("user_id"),
                    F.col("dst").alias("item_id"),
                )
                .groupBy("user_id", "item_id")
                .agg(F.count("*").cast("float").alias("rating"))
            )
        else:
            # Fallback: Coi paper_src như là user
            raw_interactions = (
                citations_df.select(
                    F.col("src").alias("user_id"),
                    F.col("dst").alias("item_id"),
                )
                .groupBy("user_id", "item_id")
                .agg(F.lit(1.0).cast("float").alias("rating"))
            )

        if min_user_interactions > 1:
            active_users = (
                raw_interactions.groupBy("user_id")
                .agg(F.count("*").alias("u_cnt"))
                .filter(F.col("u_cnt") >= min_user_interactions)
                .select("user_id")
            )
            raw_interactions = raw_interactions.join(active_users, "user_id", "inner")

        if min_item_interactions > 1:
            active_items = (
                raw_interactions.groupBy("item_id")
                .agg(F.count("*").alias("i_cnt"))
                .filter(F.col("i_cnt") >= min_item_interactions)
                .select("item_id")
            )
            raw_interactions = raw_interactions.join(active_items, "item_id", "inner")

        # 2. Sinh dense integer indices cho ALS
        user_window = Window.orderBy("user_id")
        item_window = Window.orderBy("item_id")

        user_mapping = (
            raw_interactions.select("user_id")
            .distinct()
            .withColumn("user_idx", (F.row_number().over(user_window) - 1).cast("int"))
        )
        item_mapping = (
            raw_interactions.select("item_id")
            .distinct()
            .withColumn("item_idx", (F.row_number().over(item_window) - 1).cast("int"))
        )

        return (
            raw_interactions.join(user_mapping, "user_id", "inner")
            .join(item_mapping, "item_id", "inner")
            .select("user_idx", "item_idx", "rating", "user_id", "item_id")
        )

    def process(self, raw_path: str, clean_edges: bool = True) -> tuple[DataFrame, DataFrame]:
        """End-to-end ingestion returning (papers_df, citations_df).

        Args:
            raw_path: Path to raw JSON dataset.
            clean_edges: When True, eliminates dangling edges and self-citations.
        """
        raw_df = self.load_raw_papers(raw_path)
        papers_df = self.extract_papers_df(raw_df)
        citations_df = self.extract_citations_df(raw_df)

        if clean_edges:
            citations_df = self.clean_citations_df(citations_df, papers_df)

        return papers_df, citations_df
