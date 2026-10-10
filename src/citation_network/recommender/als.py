"""Alternating Least Squares (ALS) Collaborative Filtering for citation networks."""

from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame


class ALSRecommender:
    """Trains and serves implicit collaborative filtering recommendations."""

    def __init__(
        self,
        rank: int = 50,
        max_iter: int = 10,
        reg_param: float = 0.01,
        alpha: float = 40.0,
        cold_start_strategy: str = "drop",
    ):
        self.rank = rank
        self.max_iter = max_iter
        self.reg_param = reg_param
        self.alpha = alpha
        self.cold_start_strategy = cold_start_strategy
        self.model: ALSModel | None = None

    def fit(self, interactions_df: DataFrame) -> ALSModel:
        """Train ALS model on interactions DataFrame (user_int_id, paper_int_id, rating)."""
        als = ALS(
            rank=self.rank,
            maxIter=self.max_iter,
            regParam=self.reg_param,
            alpha=self.alpha,
            userCol="user_idx",
            itemCol="paper_idx",
            ratingCol="rating",
            implicitPrefs=True,
            coldStartStrategy=self.cold_start_strategy,
        )
        self.model = als.fit(interactions_df)
        return self.model

    def recommend_for_users(self, num_items: int = 500) -> DataFrame:
        """Generate top candidate recommendations for all users."""
        if self.model is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        return self.model.recommendForAllUsers(num_items)
