"""End-to-end pipeline runner for the Citation Network Recommender System."""

import argparse
import sys

from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.utils.logger import get_logger


def run_pipeline(
    config_path: str = "conf/base/spark.yaml",
    data_path: str = "data/sample/sample_papers.json",
    dry_run: bool = False,
) -> int:
    """Run ingestion, validation, and demo scoring on dataset."""
    logger = get_logger("PipelineRunner")
    logger.info("Initializing Spark session...")

    session_mgr = SparkSessionManager(config_path)
    spark = session_mgr.build()

    try:
        logger.info(f"Loading data from {data_path}...")
        ingestion = DataIngestionPipeline(spark)
        papers_df, citations_df = ingestion.process(data_path)

        paper_count = papers_df.count()
        citation_count = citations_df.count()

        logger.info(
            f"Successfully processed {paper_count} papers and {citation_count} citation edges."
        )

        if dry_run:
            logger.info("Dry run complete. Spark session stopping.")
            return 0

        # Preview
        logger.info("Top papers preview:")
        papers_df.select("id", "title", "venue", "year", "n_citation").show(5, truncate=False)

        logger.info("Citation edges preview:")
        citations_df.show(5, truncate=False)

        return 0
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)
        return 1
    finally:
        spark.stop()


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Citation Network Pipeline Runner")
    parser.add_argument("--config", default="conf/base/spark.yaml", help="Path to Spark config")
    parser.add_argument(
        "--data", default="data/sample/sample_papers.json", help="Path to input dataset"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Execute validation without full actions"
    )
    args = parser.parse_args()

    exit_code = run_pipeline(config_path=args.config, data_path=args.data, dry_run=args.dry_run)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
