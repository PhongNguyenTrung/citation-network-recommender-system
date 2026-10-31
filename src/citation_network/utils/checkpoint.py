"""Lineage truncation for iterative DataFrame algorithms (PageRank, LPA).

Each loop iteration joins on the previous iteration's output, so the logical plan grows
linearly with the iteration count and planning time explodes on large graphs. The usual fix
(`cache()` / `sparkContext.setCheckpointDir`) is unavailable on Databricks Serverless, so we
materialize intermediate results to storage and read them back instead.
"""

import uuid

from pyspark.sql import DataFrame


class LineageCheckpointer:
    """Materializes DataFrames to Parquet to cut their lineage.

    Every run writes under its own `<checkpoint_dir>/<tag>-<uuid>` directory, so results
    returned by earlier runs (which lazily read their own files) are never overwritten.
    Within a run, iteration checkpoints alternate between two slots to bound disk usage.

    When `checkpoint_dir` is None all methods are no-ops, preserving pure lazy behaviour.
    """

    def __init__(self, checkpoint_dir: str | None, tag: str, interval: int = 5):
        if interval < 1:
            raise ValueError("checkpoint interval must be >= 1")
        self.interval = interval
        self.run_dir = (
            f"{checkpoint_dir.rstrip('/')}/{tag}-{uuid.uuid4().hex[:12]}"
            if checkpoint_dir
            else None
        )

    @property
    def enabled(self) -> bool:
        return self.run_dir is not None

    def materialize(self, df: DataFrame, name: str) -> DataFrame:
        """Write `df` to `<run_dir>/<name>` and return a DataFrame reading it back."""
        if self.run_dir is None:
            return df
        path = f"{self.run_dir}/{name}"
        df.write.mode("overwrite").parquet(path)
        return df.sparkSession.read.parquet(path)

    def maybe_checkpoint(self, df: DataFrame, iteration: int, name: str) -> DataFrame:
        """Materialize `df` after every `interval` completed iterations (1-based count).

        Slots alternate so the slot being overwritten is never the one `df` reads from.
        """
        if self.run_dir is None or iteration % self.interval != 0:
            return df
        slot = (iteration // self.interval) % 2
        return self.materialize(df, f"{name}_{slot}")
