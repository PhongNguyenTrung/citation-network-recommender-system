"""Schema definitions for academic citation network datasets."""

from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)


def get_paper_schema() -> StructType:
    """Return explicit Spark SQL StructType for AMiner DBLP JSON records.

    Explicit schemas avoid slow schema inference on multi-gigabyte files.
    """
    author_schema = StructType(
        [
            StructField("id", StringType(), True),
            StructField("name", StringType(), True),
        ]
    )

    fos_schema = StructType(
        [
            StructField("name", StringType(), True),
            StructField("w", DoubleType(), True),
        ]
    )

    return StructType(
        [
            StructField("id", StringType(), False),
            StructField("title", StringType(), True),
            StructField("authors", ArrayType(author_schema), True),
            StructField("venue", StringType(), True),
            StructField("year", IntegerType(), True),
            StructField("keywords", ArrayType(StringType()), True),
            StructField("fos", ArrayType(fos_schema), True),
            StructField("references", ArrayType(StringType()), True),
            StructField("n_citation", LongType(), True),
        ]
    )
