"""Unit tests for configuration loaders."""

from citation_network.config.spark import SparkSessionManager


def test_spark_session_manager_default_config():
    mgr = SparkSessionManager("non_existent_config.yaml")
    config = mgr.config
    assert config["app_name"] == "CitationNetworkRecommender"
    assert "spark_configs" in config


def test_spark_session_manager_file_loading():
    mgr = SparkSessionManager("conf/base/spark.yaml")
    config = mgr.config
    assert config["app_name"] == "CitationNetworkRecommender"
    assert config["master"] == "local[*]"
