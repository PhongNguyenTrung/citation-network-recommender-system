"""Unit and integration tests for data ingestion pipeline."""

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline


def test_data_ingestion_pipeline(sample_data_path):
    spark_mgr = SparkSessionManager()
    spark = spark_mgr.build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(sample_data_path)

        assert papers_df.count() == 8
        assert citations_df.count() == 10

        paper_cols = set(papers_df.columns)
        assert {"id", "title", "venue", "year", "n_citation"}.issubset(paper_cols)

        citation_cols = set(citations_df.columns)
        assert {"src", "dst"}.issubset(citation_cols)
    finally:
        spark.stop()
