"""Feature 5: Venue Recommender for researchers submitting new papers."""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame


class VenueRecommender:
    """Recommends target publication venues (conferences/journals) given reference lists and ALS factors."""

    def __init__(
        self,
        papers_df: DataFrame,
        pagerank_df: DataFrame,
        item_factors_df: DataFrame | None = None,
        item_mapping_df: DataFrame | None = None,
    ):
        self.papers_df = papers_df
        self.pagerank_df = pagerank_df
        self.item_factors_df = item_factors_df
        self.item_mapping_df = item_mapping_df

    def _attach_item_id_factors(self) -> DataFrame | None:
        if self.item_factors_df is None:
            return None
        cols = set(self.item_factors_df.columns)
        feat_col = "i_features" if "i_features" in cols else "features"
        if feat_col not in cols:
            return None
        if "item_id" in cols:
            return self.item_factors_df.select(
                F.col("item_id").alias("id"), F.col(feat_col).alias("i_features")
            )
        if "id" in cols and dict(self.item_factors_df.dtypes).get("id") == "string":
            return self.item_factors_df.select(F.col("id"), F.col(feat_col).alias("i_features"))
        if "item_idx" in cols and self.item_mapping_df is not None:
            return (
                self.item_factors_df.select("item_idx", F.col(feat_col).alias("i_features"))
                .join(
                    self.item_mapping_df.select(
                        F.col("item_idx"), F.col("item_id").alias("id")
                    ).distinct(),
                    on="item_idx",
                    how="inner",
                )
                .select("id", "i_features")
            )
        return None

    def recommend_by_references(
        self,
        reference_paper_ids: list[str],
        top_k: int = 5,
    ) -> DataFrame:
        """Aggregate venues of referenced papers, combining alignment, ALS cosine similarity, and prestige."""
        if not reference_paper_ids:
            return self.papers_df.limit(0).select(
                F.col("venue"),
                F.lit(0).cast("bigint").alias("ref_count"),
                F.lit(0.0).alias("prestige_score"),
                F.lit(0.0).alias("venue_score"),
            )

        ref_df = self.papers_df.filter(F.col("id").isin(reference_paper_ids))

        venue_agg = (
            ref_df.join(self.pagerank_df, "id", "left")
            .na.fill({"global_pagerank": 0.0})
            .filter(F.col("venue").isNotNull() & (F.col("venue") != "Unknown"))
            .groupBy("venue")
            .agg(
                F.count("*").alias("ref_count"),
                F.avg("global_pagerank").alias("prestige_score"),
            )
        )

        # Optional ALS item-factor cosine similarity between bibliography and venue papers
        id_factors = self._attach_item_id_factors()
        has_als_sim = False
        if id_factors is not None:
            ref_factors = id_factors.filter(F.col("id").isin(reference_paper_ids))
            if ref_factors.limit(1).count() > 0:
                has_als_sim = True
                ref_vec = ref_factors.select(
                    F.col("id").alias("ref_id"), F.col("i_features").alias("ref_feat")
                )
                venue_papers = (
                    self.papers_df.select("id", "venue")
                    .filter(F.col("venue").isNotNull() & (F.col("venue") != "Unknown"))
                    .join(venue_agg.select("venue"), on="venue", how="inner")
                    .join(id_factors, on="id", how="inner")
                )
                cos_expr = (
                    "aggregate(zip_with(i_features, ref_feat, (x, y) -> double(x) * double(y)), "
                    "0D, (acc, z) -> acc + z) / "
                    "(sqrt(aggregate(i_features, 0D, (acc, x) -> acc + double(x) * double(x))) * "
                    "sqrt(aggregate(ref_feat, 0D, (acc, y) -> acc + double(y) * double(y))) + 1e-12)"
                )
                venue_sim = (
                    venue_papers.crossJoin(ref_vec)
                    .withColumn("cos_sim", F.expr(cos_expr))
                    .groupBy("venue")
                    .agg(F.avg("cos_sim").alias("als_similarity"))
                )
                venue_agg = venue_agg.join(venue_sim, on="venue", how="left").na.fill(
                    {"als_similarity": 0.0}
                )

        bounds = venue_agg.agg(
            F.max("ref_count").alias("max_refs"),
            F.max("prestige_score").alias("max_pr"),
        ).first()
        max_refs = float(bounds["max_refs"]) if bounds and bounds["max_refs"] else 0.0
        max_pr = float(bounds["max_pr"]) if bounds and bounds["max_pr"] else 0.0

        ref_norm = F.col("ref_count") / F.lit(max_refs) if max_refs > 0 else F.lit(0.0)
        pr_norm = F.col("prestige_score") / F.lit(max_pr) if max_pr > 0 else F.lit(0.0)

        if has_als_sim:
            sim_norm = F.greatest(F.lit(0.0), F.col("als_similarity"))
            score_expr = (
                (F.lit(0.45) * sim_norm) + (F.lit(0.35) * ref_norm) + (F.lit(0.20) * pr_norm)
            )
        else:
            score_expr = (F.lit(0.6) * ref_norm) + (F.lit(0.4) * pr_norm)

        return (
            venue_agg.withColumn("venue_score", score_expr)
            .orderBy(F.col("venue_score").desc(), F.col("ref_count").desc())
            .limit(top_k)
        )
