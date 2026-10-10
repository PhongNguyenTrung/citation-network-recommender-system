"""Unit tests for dataset schema definitions."""

from pyspark.sql.types import StructType

from citation_network.data.schemas import get_paper_schema


def test_get_paper_schema_structure():
    schema = get_paper_schema()
    assert isinstance(schema, StructType)
    field_names = [f.name for f in schema.fields]

    assert "id" in field_names
    assert "title" in field_names
    assert "authors" in field_names
    assert "venue" in field_names
    assert "year" in field_names
    assert "references" in field_names
    assert "n_citation" in field_names
