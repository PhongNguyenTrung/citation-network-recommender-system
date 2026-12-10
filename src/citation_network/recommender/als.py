"""Alternating Least Squares (ALS) Collaborative Filtering for citation networks."""

import pyspark.sql.functions as F
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame
from pyspark.sql.window import Window


class ALSRecommender:
    """Trains and serves implicit collaborative filtering recommendations.

    Uses ``model.transform()`` for candidate scoring instead of ``recommendForAllUsers()``
    so it runs reliably on Databricks Serverless (Spark Connect) without gRPC stream resets.
    """

    def __init__(
        self,
        rank: int = 16,
        max_iter: int = 10,
        reg_param: float = 0.01,
        alpha: float = 40.0,
        cold_start_strategy: str = "drop",
        seed: int = 42,
    ):
        self.rank = rank
        self.max_iter = max_iter
        self.reg_param = reg_param
        self.alpha = alpha
        self.cold_start_strategy = cold_start_strategy
        self.seed = seed
        self.model: ALSModel | None = None
        self.user_mapping: DataFrame | None = None
        self.item_mapping: DataFrame | None = None
        self.user_factors_df: DataFrame | None = None
        self.item_factors_df: DataFrame | None = None

    def fit(self, interactions_df: DataFrame) -> ALSModel:
        """Train ALS model on interactions DataFrame (user_idx, item_idx, rating)."""
        if {"user_id", "user_idx"}.issubset(interactions_df.columns):
            self.user_mapping = interactions_df.select("user_id", "user_idx").distinct()
        if {"item_id", "item_idx"}.issubset(interactions_df.columns):
            self.item_mapping = interactions_df.select("item_id", "item_idx").distinct()

        als = ALS(
            rank=self.rank,
            maxIter=self.max_iter,
            regParam=self.reg_param,
            alpha=self.alpha,
            userCol="user_idx",
            itemCol="item_idx",
            ratingCol="rating",
            implicitPrefs=True,
            coldStartStrategy=self.cold_start_strategy,
            seed=self.seed,
        )
        self.model = als.fit(interactions_df)
        try:
            self.user_factors_df = self.model.userFactors.select(
                F.col("id").cast("int").alias("user_idx"),
                F.col("features").alias("u_features"),
            )
            self.item_factors_df = self.model.itemFactors.select(
                F.col("id").cast("int").alias("item_idx"),
                F.col("features").alias("i_features"),
            )
        except Exception:
            self.user_factors_df = None
            self.item_factors_df = None
        return self.model

    def set_factors(
        self,
        user_factors_df: DataFrame,
        item_factors_df: DataFrame,
        user_mapping: DataFrame | None = None,
        item_mapping: DataFrame | None = None,
    ) -> None:
        """Attach pre-materialized user and item factor DataFrames (e.g., from Delta tables)."""
        self.user_factors_df = user_factors_df.select(
            F.col("user_idx").cast("int").alias("user_idx"),
            F.col("u_features"),
        )
        self.item_factors_df = item_factors_df.select(
            F.col("item_idx").cast("int").alias("item_idx"),
            F.col("i_features"),
        )
        if user_mapping is not None:
            self.user_mapping = user_mapping.select("user_id", "user_idx").distinct()
        if item_mapping is not None:
            self.item_mapping = item_mapping.select("item_id", "item_idx").distinct()

    def _has_factors(self) -> bool:
        return self.user_factors_df is not None and self.item_factors_df is not None

    def score_candidates(self, candidates_df: DataFrame) -> DataFrame:
        """Score (user_idx, item_idx) or (user_id, id) pairs.

        Uses SQL factor dot-product when ``user_factors_df`` and ``item_factors_df`` are available
        (avoiding Spark Connect MLCache gRPC stream timeouts), otherwise ``model.transform()``.
        """
        if self.model is None and not self._has_factors():
            raise RuntimeError("Model is not fitted. Call fit() or set_factors() first.")

        df = candidates_df
        if "user_idx" not in df.columns:
            if "user_id" in df.columns and self.user_mapping is not None:
                df = df.join(self.user_mapping, "user_id", "inner")
            else:
                raise RuntimeError(
                    "user_idx is required, or user_mapping must be set to map user_id."
                )
        if "item_idx" not in df.columns:
            join_col = "item_id" if "item_id" in df.columns else "id"
            if join_col in df.columns and self.item_mapping is not None:
                df = df.join(
                    self.item_mapping.withColumnRenamed("item_id", join_col),
                    join_col,
                    "inner",
                )
            else:
                raise RuntimeError(
                    "item_idx is required, or item_mapping must be set to map item_id/id."
                )

        if self.user_factors_df is not None and self.item_factors_df is not None:
            scored = (
                df.join(self.user_factors_df, "user_idx", "left")
                .join(self.item_factors_df, "item_idx", "left")
                .withColumn(
                    "als_score",
                    F.when(
                        F.col("u_features").isNotNull() & F.col("i_features").isNotNull(),
                        F.expr(
                            "aggregate(zip_with(u_features, i_features, "
                            "(x, y) -> double(x) * double(y)), 0D, (acc, z) -> acc + z)"
                        ),
                    ).otherwise(F.lit(0.0)),
                )
                .drop("u_features", "i_features")
            )
        else:
            assert self.model is not None
            scored = (
                self.model.transform(df)
                .withColumn("als_score", F.coalesce(F.col("prediction").cast("double"), F.lit(0.0)))
                .drop("prediction")
            )

        if "id" not in scored.columns:
            if "item_id" in scored.columns:
                scored = scored.withColumnRenamed("item_id", "id")
            elif self.item_mapping is not None:
                scored = scored.join(
                    self.item_mapping.withColumnRenamed("item_id", "id"),
                    "item_idx",
                    "left",
                )
        return scored

    def recommend_for_user(
        self,
        user_id: str,
        candidate_items_df: DataFrame | None = None,
        top_k: int = 100,
    ) -> DataFrame:
        """Generate top-K candidate recommendations `(id, als_score)` for a single user."""
        if self.model is None and not self._has_factors():
            raise RuntimeError("Model is not fitted. Call fit() or set_factors() first.")
        if self.user_mapping is None or self.item_mapping is None:
            raise RuntimeError(
                "User/item mappings are required. Pass full interactions_df to fit() or set_factors()."
            )

        user_row = self.user_mapping.filter(F.col("user_id") == user_id).select("user_idx")
        items = self.item_mapping.withColumnRenamed("item_id", "id")
        if candidate_items_df is not None:
            items = items.join(candidate_items_df.select("id").distinct(), "id", "inner")

        pairs = user_row.crossJoin(items)
        return (
            self.score_candidates(pairs)
            .select("id", "als_score")
            .orderBy(F.col("als_score").desc())
            .limit(top_k)
        )

    def recommend_for_users(
        self,
        num_items: int = 10,
        users_df: DataFrame | None = None,
    ) -> DataFrame:
        """Generate top-K recommendations per user via factor dot-product or `model.transform`."""
        if self.model is None and not self._has_factors():
            raise RuntimeError("Model is not fitted. Call fit() or set_factors() first.")
        if self.user_mapping is None or self.item_mapping is None:
            raise RuntimeError(
                "User/item mappings are required. Pass full interactions_df to fit() or set_factors()."
            )

        target_users = self.user_mapping
        if users_df is not None:
            join_col = "user_id" if "user_id" in users_df.columns else "user_idx"
            target_users = target_users.join(
                users_df.select(join_col).distinct(), join_col, "inner"
            )

        pairs = target_users.crossJoin(self.item_mapping.withColumnRenamed("item_id", "id"))
        scored = self.score_candidates(pairs)
        w = Window.partitionBy("user_idx").orderBy(F.col("als_score").desc())
        return (
            scored.withColumn("rank", F.row_number().over(w))
            .filter(F.col("rank") <= num_items)
            .select("user_idx", "user_id", "item_idx", "id", "als_score", "rank")
        )
