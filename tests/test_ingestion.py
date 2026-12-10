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
        valid_ids = {row.id for row in papers_df.select("id").collect()}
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


def _write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def test_load_aminer_dump_one_record_per_line(tmp_path):
    """AMiner DBLP v12 layout: `[`, one record per line with leading commas, `]`."""
    dump = tmp_path / "dblp.v12.json"
    _write_lines(
        dump,
        [
            "[",
            '{"id": 1, "title": "A", "venue": {"raw": "NeurIPS", "id": 11}, "year": 2017, '
            '"authors": [{"name": "X", "org": "O", "id": 7}], "references": [2, 3], "n_citation": 5}',
            ',{"id": 2, "title": "B", "venue": {"raw": "", "id": 12}, "year": 2015, '
            '"references": [3], "n_citation": 9}',
            ',{"id": 3, "title": "C", "venue": {"raw": " ICML "}, "year": 2012, "n_citation": 20}',
            "]",
        ],
    )
    spark = SparkSessionManager().build()
    try:
        pipeline = DataIngestionPipeline(spark)
        assert pipeline._is_line_delimited(str(dump))

        papers_df, citations_df = pipeline.process(str(dump))
        papers = {row.id: row for row in papers_df.collect()}

        assert set(papers) == {"1", "2", "3"}
        assert papers["1"].venue == "NeurIPS"
        assert papers["2"].venue == "Unknown"  # empty raw venue
        assert papers["3"].venue == "ICML"
        assert papers["1"].authors[0].id == "7"
        assert {(r.src, r.dst) for r in citations_df.collect()} == {
            ("1", "2"),
            ("1", "3"),
            ("2", "3"),
        }
    finally:
        spark.stop()


def test_load_json_lines_with_string_venue(tmp_path):
    jsonl = tmp_path / "papers.jsonl"
    _write_lines(
        jsonl,
        [
            '{"id": "p1", "title": "A", "venue": "KDD", "references": ["p2"]}',
            '{"id": "p2", "title": "B", "venue": null, "year": 0}',
            '{"id": "p3", "title": "C", "year": 1899}',
            '{"id": "p4", "title": "D", "year": 1854}',
            '{"id": "p5", "title": "E", "year": 1800}',
        ],
    )
    spark = SparkSessionManager().build()
    try:
        papers_df, citations_df = DataIngestionPipeline(spark).process(str(jsonl))
        rows = {row.id: row for row in papers_df.collect()}
        assert rows["p1"].venue == "KDD" and rows["p2"].venue == "Unknown"
        # Missing, invalid and placeholder (1800, 1899) years stay null; genuine old years are kept
        assert {pid: row.year for pid, row in rows.items()} == {
            "p1": None,
            "p2": None,
            "p3": None,
            "p4": 1854,
            "p5": None,
        }
        assert citations_df.count() == 1
    finally:
        spark.stop()


def test_create_interactions_falls_back_when_author_id_is_empty(tmp_path):
    jsonl = tmp_path / "empty_author_id.jsonl"
    _write_lines(
        jsonl,
        [
            '{"id": "p1", "title": "A", "authors": [{"id": "", "name": " Jane Doe "}], "references": ["p2"]}',
            '{"id": "p2", "title": "B", "authors": [{"id": "a2", "name": "Bob"}]}',
        ],
    )
    spark = SparkSessionManager().build()
    try:
        pipeline = DataIngestionPipeline(spark)
        papers_df, citations_df = pipeline.process(str(jsonl))
        interactions = pipeline.create_interactions_df(papers_df, citations_df)
        user_ids = {r["user_id"] for r in interactions.select("user_id").collect()}
        assert user_ids == {"jane doe"}
    finally:
        spark.stop()


def test_pretty_printed_sample_detected_as_multiline(sample_data_path, tmp_path):
    # Nested author object alone on a line must not be mistaken for a whole record
    pretty = tmp_path / "pretty.json"
    _write_lines(
        pretty,
        [
            "[",
            "  {",
            '    "id": "p1",',
            '    "title": "A",',
            '    "authors": [',
            '      {"id": "a1", "name": "X"}',
            "    ]",
            "  }",
            "]",
        ],
    )
    spark = SparkSessionManager().build()
    try:
        pipeline = DataIngestionPipeline(spark)
        assert not pipeline._is_line_delimited(sample_data_path)
        assert not pipeline._is_line_delimited(str(pretty))
        assert [row.id for row in pipeline.process(str(pretty))[0].collect()] == ["p1"]
    finally:
        spark.stop()
