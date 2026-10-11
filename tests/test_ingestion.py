"""Unit and integration tests for enhanced data ingestion pipeline."""

import os
import tempfile

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline


def test_data_ingestion_pipeline(sample_data_path):
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path, clean_edges=False)

        assert papers_df.count() == 8
        assert citations_df.count() == 10

        paper_cols = set(papers_df.columns)
        assert {"id", "title", "venue", "year", "n_citation"}.issubset(paper_cols)

        citation_cols = set(citations_df.columns)
        assert {"src", "dst"}.issubset(citation_cols)
    finally:
        spark.stop()


def test_clean_citations_filtering(sample_data_path):
    """Test that clean_citations_df removes dangling edges and self-citations."""
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, raw_citations_df = pipeline.process(sample_data_path, clean_edges=False)

        cleaned_citations = pipeline.clean_citations_df(raw_citations_df, papers_df)
        assert cleaned_citations.count() <= raw_citations_df.count()

        # Both src and dst must exist in papers_df
        valid_ids = set([row.id for row in papers_df.select("id").collect()])
        for row in cleaned_citations.collect():
            assert row.src in valid_ids
            assert row.dst in valid_ids
            assert row.src != row.dst
    finally:
        spark.stop()


def test_parquet_export_and_load(sample_data_path):
    """Test Snappy-compressed Parquet save and load methods."""
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, _ = pipeline.process(sample_data_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "papers_parquet")
            pipeline.save_as_parquet(papers_df, out_path)

            loaded_df = pipeline.load_parquet(out_path)
            assert loaded_df.count() == papers_df.count()
            assert set(loaded_df.columns) == set(papers_df.columns)
    finally:
        spark.stop()


def test_create_interactions_df(sample_data_path):
    """Test implicit feedback matrix creation for Spark MLlib ALS."""
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path)

        interactions_df = pipeline.create_interactions_df(papers_df, citations_df)

        assert interactions_df.count() > 0
        expected_cols = {"user_idx", "item_idx", "rating", "user_id", "item_id"}
        assert expected_cols.issubset(set(interactions_df.columns))

        # Check types
        schema_dict = dict(interactions_df.dtypes)
        assert schema_dict["user_idx"] == "int"
        assert schema_dict["item_idx"] == "int"
        assert schema_dict["rating"] == "float"
    finally:
        spark.stop()
