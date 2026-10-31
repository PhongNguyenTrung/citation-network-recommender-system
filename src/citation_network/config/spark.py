"""Spark session builder and environment manager."""

import os
from typing import Any

import yaml
from pyspark.sql import SparkSession


class SparkSessionManager:
    """Enterprise-grade SparkSession factory supporting local, cluster, and Databricks runs."""

    def __init__(self, config_path: str | None = None):
        self.config_path = config_path or "conf/base/spark.yaml"
        self.config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        if os.path.exists(self.config_path):
            with open(self.config_path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {
            "app_name": "CitationNetworkRecommender",
            "master": "local[*]",
            "log_level": "WARN",
            "spark_configs": {
                "spark.driver.memory": "2g",
                "spark.sql.shuffle.partitions": "10",
            },
        }

    def build(self) -> SparkSession:
        """Create or retrieve active SparkSession with required extensions."""
        app_name = self.config.get("app_name", "CitationNetworkRecommender")
        master = self.config.get("master", "local[*]")

        builder = SparkSession.builder.appName(app_name)

        # Databricks supplies master automatically
        if "DATABRICKS_RUNTIME_VERSION" not in os.environ and master:
            builder = builder.master(master)

        for key, value in self.config.get("spark_configs", {}).items():
            builder = builder.config(key, str(value))

        spark = builder.getOrCreate()
        log_level = self.config.get("log_level", "WARN")
        try:
            spark.sparkContext.setLogLevel(log_level)
        except Exception:
            pass
        return spark
