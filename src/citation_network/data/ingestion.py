"""Ingestion and transformation pipeline for academic citation datasets."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession

from .schemas import get_paper_schema


class DataIngestionPipeline:
    """Reads raw JSON records and transforms them into normalized papers and citation edges DataFrames."""

    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.schema = get_paper_schema()

    def load_raw_papers(self, file_path: str, multiline: bool = True) -> DataFrame:
        """Load JSON records using explicit schema."""
        return (
            self.spark.read.schema(self.schema)
            .option("multiline", str(multiline).lower())
            .json(file_path)
        )

    def extract_papers_df(self, raw_df: DataFrame) -> DataFrame:
        """Extract and clean paper attributes."""
        return raw_df.select(
            F.col("id").alias("id"),
            F.coalesce(F.col("title"), F.lit("Untitled")).alias("title"),
            F.coalesce(F.col("venue"), F.lit("Unknown")).alias("venue"),
            F.coalesce(F.col("year"), F.lit(0)).alias("year"),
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

    def process(self, raw_path: str) -> tuple[DataFrame, DataFrame]:
        """End-to-end ingestion returning (papers_df, citations_df)."""
        raw_df = self.load_raw_papers(raw_path)
        papers_df = self.extract_papers_df(raw_df)
        citations_df = self.extract_citations_df(raw_df)
        return papers_df, citations_df
