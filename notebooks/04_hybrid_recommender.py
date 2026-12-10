# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 🎯 Notebook 04: Collaborative Filtering (MLlib ALS), Hybrid Ranking & Ablation Study
# MAGIC **Big Data Course (CO3061 / CO3062 / CO5135) | HPC Lab – CSE – HCMUT**
# MAGIC
# MAGIC ## 🎯 Mục tiêu (Objectives)
# MAGIC Triển khai trọn vẹn **Track B (Collaborative Filtering)** và **Hybrid Recommender (Feature 1)** trên tập dữ liệu **AMiner DBLP V12** (`4.894.081` bài báo, `45.564.149` cạnh trích dẫn):
# MAGIC 1. **Phân chia Train/Test theo Thời gian (Temporal Split)**:
# MAGIC    - Huấn luyện trên các trích dẫn xuất phát từ bài báo xuất bản **trước năm cắt `SPLIT_YEAR` (`< 2018`)**.
# MAGIC    - Đánh giá khả năng dự đoán **trích dẫn mới (novel citations)** của cùng tác giả từ **`SPLIT_YEAR` trở đi (`≥ 2018`)**.
# MAGIC 2. **Lọc Lõi Cộng tác (`k-core`) & Huấn luyện MLlib ALS trên Serverless**:
# MAGIC    - Loại bỏ nhiễu đuôi dài (các thực thể chỉ có vài tương tác) để giữ dung lượng ma trận nhân tử `(userFactors + itemFactors)` nằm gọn dưới **giới hạn 100 MB/model của Databricks Serverless**.
# MAGIC    - Lưu trữ bảng `als_train_interactions` và `als_item_factors` xuống Delta Lake để cắt đứt kế hoạch thực thi (lineage) trước khi chạy vòng lặp ALS.
# MAGIC 3. **Case Study Gợi ý Cá nhân hóa (Feature 1 Demo)**:
# MAGIC    - Kết hợp **ALS (`score_candidates` qua `model.transform`)** + **Multi-Seed Personalized PageRank (PPR)** + **Recency Boost** qua [`HybridRanker`](../src/citation_network/recommender/hybrid.py).
# MAGIC 4. **Thực nghiệm Ablation Study (4 Cấu hình + 2 Baseline)**, xếp hạng trên **toàn bộ danh mục** bài báo:
# MAGIC    - So sánh định lượng `Precision@10`, `Recall@10`, `NDCG@10` và `HitRate@10` giữa:
# MAGIC      - **Baseline**: Random và Popularity
# MAGIC      - **Exp 1**: Graph-only (`PPR`)
# MAGIC      - **Exp 2**: Collaborative Filtering-only (`ALS`)
# MAGIC      - **Exp 3**: Hybrid (`ALS + PPR`)
# MAGIC      - **Exp 4**: Full Hybrid (`ALS + PPR + Recency Boost`)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1. Khởi tạo môi trường & PySpark Session

# COMMAND ----------
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np

possible_roots = [os.path.abspath(".."), os.path.abspath(".")]
repo_root = next(
    (r for r in possible_roots if os.path.isdir(os.path.join(r, "src", "citation_network"))),
    os.path.abspath(".."),
)
src_dir = os.path.join(repo_root, "src")
if src_dir not in sys.path:
    sys.path.append(src_dir)

if "spark" not in globals():
    from citation_network.config.spark import SparkSessionManager

    spark = SparkSessionManager().build()

if "display" not in globals():

    def display(df):
        return df.show(20, truncate=False) if hasattr(df, "show") else print(df)


import pyspark.sql.functions as F
from pyspark.sql.window import Window

from citation_network.data.ingestion import DataIngestionPipeline, author_user_id
from citation_network.graph.pagerank import PageRankAnalyzer
from citation_network.recommender.als import ALSRecommender
from citation_network.recommender.hybrid import HybridRanker
from citation_network.utils.metrics import evaluate_rankings

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ or "connect" in type(spark).__module__
TARGET_SCHEMA = "workspace.default"
PAPERS_TABLE = f"{TARGET_SCHEMA}.papers"
CITATIONS_TABLE = f"{TARGET_SCHEMA}.citations"
TRAIN_PAGERANK_TABLE = f"{TARGET_SCHEMA}.train_pagerank"
INTERACTIONS_TABLE = f"{TARGET_SCHEMA}.als_train_interactions"
USER_FACTORS_TABLE = f"{TARGET_SCHEMA}.als_user_factors"
ITEM_FACTORS_TABLE = f"{TARGET_SCHEMA}.als_item_factors"
REUSE_TRAINED_ALS = True  # Đặt False nếu muốn ép huấn luyện lại từ đầu trên Databricks

print(f"✅ Spark Version: {spark.version}")
print(f"✅ Databricks / Spark Connect: {ON_DATABRICKS}")
print(f"✅ Repo Root: {repo_root}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2. Nạp dữ liệu & Thiết lập Giao thức Chia Train/Test theo Thời gian (Temporal Split)
# MAGIC
# MAGIC Để tránh rò rỉ dữ liệu tương lai (*data leakage*):
# MAGIC - **Tập Huấn luyện (`train_citations`)**: các trích dẫn `src -> dst` mà bài trích dẫn `src` xuất bản trước `SPLIT_YEAR` (`year(src) < SPLIT_YEAR`) và bài được trích dẫn `dst` cũng xuất bản trước `SPLIT_YEAR`.
# MAGIC - **Tập Kiểm thử (`test_citations`)**: các trích dẫn từ bài báo xuất bản trong giai đoạn `year(src) >= SPLIT_YEAR` trỏ tới các bài báo ứng viên đã tồn tại trong danh mục (`year(dst) < SPLIT_YEAR`), **loại trừ** các bài mà tác giả đó đã từng trích dẫn trong tập huấn luyện.

# COMMAND ----------
t0 = time.time()

if ON_DATABRICKS:
    missing_tables = [
        t for t in (PAPERS_TABLE, CITATIONS_TABLE) if not spark.catalog.tableExists(t)
    ]
    if missing_tables:
        raise RuntimeError(
            f"Chưa có bảng {missing_tables}: chạy notebook 00_ingest_aminer trước "
            "(xem docs/runbook_real_data.md)."
        )
    print(f"📂 Đọc bảng Delta: {PAPERS_TABLE}, {CITATIONS_TABLE}")
    papers_df = spark.table(PAPERS_TABLE)
    citations_df = spark.table(CITATIONS_TABLE)

    # Cấu hình cho dữ liệu thật DBLP V12 (4.9M bài, 45.5M cạnh)
    SPLIT_YEAR = 2018
    MIN_USER_INTERACTIONS = 35
    MIN_ITEM_INTERACTIONS = 35
    ALS_RANK = 12
    ALS_MAX_ITER = 8
    N_EVAL_USERS = 150
    RETRIEVE_ALS = 200  # top-N theo ALS trên toàn bộ danh mục
    RETRIEVE_GRAPH = 200  # top-N lân cận 1-hop của lịch sử đọc
    RETRIEVE_POP = 100  # top-N bài phổ biến trong tập train
else:
    # Cấu hình chạy local trên tập mẫu Tier 1B (2.000 bài, ~10.871 cạnh)
    data_candidates = [
        os.path.join(repo_root, "data", "sample", "tier1_papers.json"),
        "data/sample/tier1_papers.json",
        os.path.join(repo_root, "data", "sample", "sample_papers.json"),
        "data/sample/sample_papers.json",
    ]
    dataset_path = next((p for p in data_candidates if os.path.exists(p)), data_candidates[-1])
    print(f"📂 Chạy local với dataset mẫu: {dataset_path}")
    ingestion = DataIngestionPipeline(spark)
    papers_df, citations_df = ingestion.process(dataset_path, clean_edges=True)

    SPLIT_YEAR = 2021
    MIN_USER_INTERACTIONS = 2
    MIN_ITEM_INTERACTIONS = 2
    ALS_RANK = 8
    ALS_MAX_ITER = 5
    N_EVAL_USERS = 30
    RETRIEVE_ALS = 50
    RETRIEVE_GRAPH = 50
    RETRIEVE_POP = 20

# Gắn năm xuất bản cho cả src và dst của mỗi cạnh trích dẫn
paper_years = papers_df.filter(F.col("year").isNotNull()).select(
    F.col("id"), F.col("year").cast("int").alias("year")
)

edges_with_year = citations_df.join(
    paper_years.select(F.col("id").alias("src"), F.col("year").alias("src_year")),
    "src",
    "inner",
).join(
    paper_years.select(F.col("id").alias("dst"), F.col("year").alias("dst_year")),
    "dst",
    "inner",
)

train_citations_df = edges_with_year.filter(
    (F.col("src_year") < SPLIT_YEAR) & (F.col("dst_year") < SPLIT_YEAR)
).select("src", "dst")

test_citations_df = edges_with_year.filter(
    (F.col("src_year") >= SPLIT_YEAR) & (F.col("dst_year") < SPLIT_YEAR)
).select("src", "dst")

train_papers_df = papers_df.filter(F.col("year").isNotNull() & (F.col("year") < SPLIT_YEAR))

n_train_edges = train_citations_df.count()
n_test_edges = test_citations_df.count()
print(
    f"⏱️ Phân chia Temporal Split (SPLIT_YEAR = {SPLIT_YEAR}) hoàn tất trong {time.time() - t0:.1f}s:"
)
print(f"   • Cạnh huấn luyện (< {SPLIT_YEAR}): {n_train_edges:,}")
print(f"   • Cạnh kiểm thử   (≥ {SPLIT_YEAR} → < {SPLIT_YEAR}): {n_test_edges:,}")

# Tính PageRank chỉ trên đồ thị huấn luyện (< SPLIT_YEAR) để tránh rò rỉ dữ liệu tương lai
t_pr = time.time()
if ON_DATABRICKS:
    if REUSE_TRAINED_ALS and spark.catalog.tableExists(TRAIN_PAGERANK_TABLE):
        print(f"♻️ Tái sử dụng bảng PageRank tập huấn luyện (< {SPLIT_YEAR}): {TRAIN_PAGERANK_TABLE}")
        global_pr_df = spark.table(TRAIN_PAGERANK_TABLE).select("id", "global_pagerank")
    else:
        spark.sql(f"CREATE VOLUME IF NOT EXISTS {TARGET_SCHEMA}.checkpoints")
        ckpt_dir = f"/Volumes/{TARGET_SCHEMA.replace('.', '/')}/checkpoints/train_graph"
        print(f"🧮 Tính PageRank (15 vòng lặp) trên đồ thị huấn luyện (< {SPLIT_YEAR})...")
        pr_analyzer = PageRankAnalyzer(
            vertices_df=train_papers_df,
            edges_df=train_citations_df,
            reset_prob=0.15,
            checkpoint_dir=ckpt_dir,
        )
        global_pr_df = pr_analyzer.run_global_pagerank(max_iter=15).select("id", "global_pagerank")
        global_pr_df.write.mode("overwrite").saveAsTable(TRAIN_PAGERANK_TABLE)
        global_pr_df = spark.table(TRAIN_PAGERANK_TABLE).select("id", "global_pagerank")
        print(
            f"✅ Đã lưu PageRank tập huấn luyện ({global_pr_df.count():,} đỉnh) vào {TRAIN_PAGERANK_TABLE} trong {time.time() - t_pr:.1f}s"
        )
else:
    pr_analyzer = PageRankAnalyzer(vertices_df=train_papers_df, edges_df=train_citations_df)
    global_pr_df = pr_analyzer.run_global_pagerank(max_iter=5).select("id", "global_pagerank")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3. Xây dựng Ma trận Tương tác Lõi (`k-core`) & Huấn luyện MLlib ALS (Track B)
# MAGIC
# MAGIC **Lý do lọc ngưỡng hoạt động (`MIN_USER_INTERACTIONS`, `MIN_ITEM_INTERACTIONS`)**:
# MAGIC 1. **Về mặt thuật toán**: Trên mạng trích dẫn tuân theo phân phối lũy thừa, >75% tác giả và bài báo chỉ có 1–3 lượt tương tác. Các hàng/cột quá thưa không mang tín hiệu đồng trích dẫn (co-citation) cho phân rã ma trận ALS.
# MAGIC 2. **Về mặt hệ thống phân tán**: Databricks Serverless giới hạn mỗi model `pyspark.ml` tối đa **100 MB**. Lọc lõi cộng tác giúp tổng số thực thể `(users + items)` nằm trong khoảng an toàn, giữ dung lượng model khoảng **30–65 MB** ở `rank = 12`, trong khi các bài báo/tác giả ở phần đuôi dài sẽ được **Personalized PageRank (Track A)** và **Recency** bù đắp trong mô hình Lai.

# COMMAND ----------
t0 = time.time()
ingestion = DataIngestionPipeline(spark)

als_recommender = ALSRecommender(
    rank=ALS_RANK,
    max_iter=ALS_MAX_ITER,
    reg_param=0.05,
    alpha=40.0,
    cold_start_strategy="drop",
    seed=42,
)

if (
    ON_DATABRICKS
    and REUSE_TRAINED_ALS
    and spark.catalog.tableExists(INTERACTIONS_TABLE)
    and spark.catalog.tableExists(USER_FACTORS_TABLE)
    and spark.catalog.tableExists(ITEM_FACTORS_TABLE)
):
    print(
        f"♻️ Tái sử dụng bảng ALS đã huấn luyện: {INTERACTIONS_TABLE}, {USER_FACTORS_TABLE}, {ITEM_FACTORS_TABLE}"
    )
    train_interactions_df = spark.table(INTERACTIONS_TABLE)
else:
    if ON_DATABRICKS and REUSE_TRAINED_ALS and spark.catalog.tableExists(INTERACTIONS_TABLE):
        print(f"♻️ Tái sử dụng bảng ma trận tương tác: {INTERACTIONS_TABLE}")
        train_interactions_df = spark.table(INTERACTIONS_TABLE)
    else:
        raw_train_interactions = ingestion.create_interactions_df(
            papers_df=papers_df,
            citations_df=train_citations_df,
            min_user_interactions=MIN_USER_INTERACTIONS,
            min_item_interactions=MIN_ITEM_INTERACTIONS,
        )
        if ON_DATABRICKS:
            raw_train_interactions.write.mode("overwrite").saveAsTable(INTERACTIONS_TABLE)
            train_interactions_df = spark.table(INTERACTIONS_TABLE)
        else:
            train_interactions_df = raw_train_interactions

    t_als = time.time()
    als_model = als_recommender.fit(train_interactions_df)
    print(f"✅ Huấn luyện ALS hoàn tất trong {time.time() - t_als:.1f}s")

    if ON_DATABRICKS:
        als_model.userFactors.select(
            F.col("id").cast("int").alias("user_idx"),
            F.col("features").alias("u_features"),
        ).write.mode("overwrite").saveAsTable(USER_FACTORS_TABLE)

        als_model.itemFactors.select(
            F.col("id").cast("int").alias("item_idx"),
            F.col("features").alias("i_features"),
        ).write.mode("overwrite").saveAsTable(ITEM_FACTORS_TABLE)
        print(f"💾 Đã lưu bảng nhân tử ALS: {USER_FACTORS_TABLE}, {ITEM_FACTORS_TABLE}")

if ON_DATABRICKS:
    als_recommender.user_mapping = train_interactions_df.select("user_id", "user_idx").distinct()
    als_recommender.item_mapping = train_interactions_df.select("item_id", "item_idx").distinct()
    u_tbl = spark.table(USER_FACTORS_TABLE)
    i_tbl = spark.table(ITEM_FACTORS_TABLE)
    u_col = "u_features" if "u_features" in u_tbl.columns else "features"
    i_col = "i_features" if "i_features" in i_tbl.columns else "features"
    u_factors_df = u_tbl.select(
        F.col("user_idx").cast("int").alias("user_idx"),
        F.col(u_col).alias("u_features"),
    )
    if "item_idx" in i_tbl.columns:
        i_factors_df = i_tbl.select(
            F.col("item_idx").cast("int").alias("item_idx"),
            F.col(i_col).alias("i_features"),
        )
    else:
        i_factors_df = (
            i_tbl.select(F.col("id").alias("item_id"), F.col(i_col).alias("i_features"))
            .join(als_recommender.item_mapping, "item_id", "inner")
            .select(F.col("item_idx").cast("int").alias("item_idx"), F.col("i_features"))
        )
    als_recommender.set_factors(
        user_factors_df=u_factors_df,
        item_factors_df=i_factors_df,
    )

stats_row = train_interactions_df.agg(
    F.count("*").alias("n_interactions"),
    F.countDistinct("user_idx").alias("n_users"),
    F.countDistinct("item_idx").alias("n_items"),
).first()

n_interactions = int(stats_row["n_interactions"] or 0)
n_als_users = int(stats_row["n_users"] or 0)
n_als_items = int(stats_row["n_items"] or 0)
est_model_mb = (n_als_users + n_als_items) * ALS_RANK * 4 / 1e6

print(
    f"📊 Ma trận tương tác lõi ALS (ngưỡng ≥ {MIN_USER_INTERACTIONS}, tổng bước 3: {time.time() - t0:.1f}s):"
)
print(f"   • Số cặp tương tác (user, item): {n_interactions:,}")
print(f"   • Số tác giả (users):            {n_als_users:,}")
print(f"   • Số bài báo (items):            {n_als_items:,}")
print(
    f"   • Ước lượng kích thước nhân tử:  {est_model_mb:.1f} MB @ rank={ALS_RANK} (Giới hạn Serverless: 100 MB)"
)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4. Giao thức đánh giá: Xếp hạng trên Toàn bộ Danh mục (Full-Catalog Ranking)
# MAGIC
# MAGIC **Vì sao đổi giao thức:** bản trước chấm điểm trên ~204 ứng viên/người **có cài sẵn toàn bộ 30 đáp án**
# MAGIC (≈ 14,7% ứng viên là đáp án) cùng 150 mẫu âm lấy từ các bài phổ biến nhất. Khi đó một bộ xếp hạng
# MAGIC ngẫu nhiên cũng đạt `P@10 ≈ 0,147`, `HitRate@10 ≈ 0,80`, cao hơn mọi cấu hình. Giao thức mới không đưa đáp án vào ứng viên:
# MAGIC
# MAGIC 1. **Danh mục $I$**: toàn bộ bài báo trong lõi ALS. Với mỗi nhà nghiên cứu $u$, loại các bài đã trích dẫn trước đó $S_u$.
# MAGIC 2. **Chọn $U_{\text{eval}}$**: lấy mẫu giả ngẫu nhiên tất định theo `xxhash64(user_id)` trong nhóm đủ điều kiện
# MAGIC    (35..150 bài train, 5..30 trích dẫn mới), không ưu tiên người có nhiều đáp án.
# MAGIC 3. **Hai giai đoạn retrieve → rank** (giống một hệ gợi ý chạy thật):
# MAGIC    - *Retrieve*: $C_u$ = top-`RETRIEVE_ALS` theo ALS trên **toàn bộ** $I$ ∪ top-`RETRIEVE_GRAPH` lân cận 1-hop của $S_u$
# MAGIC      ∪ top-`RETRIEVE_POP` bài phổ biến. **Không** thêm đáp án $T_u$.
# MAGIC    - *Rank*: chấm ALS, PPR, Recency trên $C_u$, chuẩn hóa Min-Max theo từng người, xếp hạng theo trọng số $(\alpha, \beta, \gamma)$.
# MAGIC 4. **Metric** tính trên toàn bộ $T_u$: đáp án không được retrieve vẫn tính là trượt.
# MAGIC    `Pool Recall` = tỷ lệ đáp án lọt vào $C_u$, là trần của giai đoạn rank.
# MAGIC 5. **Baseline**: *Random* (10 bài ngẫu nhiên từ $I \setminus S_u$) và *Popularity* (10 bài được trích nhiều nhất trong tập train, trừ $S_u$).
# MAGIC 6. Trọng số $(\alpha, \beta, \gamma)$ được đặt trước, **không** dò trên tập test.
# MAGIC
# MAGIC **Ba thành phần điểm** trên mỗi cặp $(u, i) \in C_u$:
# MAGIC - $\widetilde{S}_{\text{ALS}}(u, i)$: tích vô hướng vector ẩn ALS.
# MAGIC - $\widetilde{S}_{\text{PPR}}(u, i)$: xấp xỉ PPR 2 bước từ $S_u$ (trích dẫn trực tiếp 1-hop hai chiều, đồng tham khảo 2-hop) cộng uy tín `global_pagerank`.
# MAGIC - $\text{RecencyBoost}(i)$: ưu tiên bài xuất bản trong cửa sổ `[SPLIT_YEAR - 6, SPLIT_YEAR - 1]`.

# COMMAND ----------
t0 = time.time()

# 1. Tác giả của các bài báo trong giai đoạn kiểm thử (>= SPLIT_YEAR)
test_papers_authors = (
    papers_df.filter(
        F.col("year").isNotNull()
        & (F.col("year") >= SPLIT_YEAR)
        & F.col("authors").isNotNull()
        & (F.size(F.col("authors")) > 0)
    )
    .select(F.col("id").alias("src"), F.explode("authors").alias("a"))
    .select(
        "src",
        # Same rule as training interactions (trimmed id, else normalized name)
        author_user_id(F.col("a")).alias("user_id"),
    )
    .filter(F.col("user_id").isNotNull() & (F.col("user_id") != ""))
)

# Lịch sử huấn luyện của các user trong lõi ALS
train_user_items = train_interactions_df.select(
    "user_id", "user_idx", "item_id", "item_idx", "rating"
)
als_users_distinct = train_user_items.select("user_id", "user_idx").distinct()
als_items_distinct = train_user_items.select("item_id", "item_idx").distinct()

test_user_items = (
    test_papers_authors.join(test_citations_df, "src", "inner")
    .select("user_id", F.col("dst").alias("item_id"))
    .distinct()
    .join(als_users_distinct, "user_id", "inner")
    .join(als_items_distinct, "item_id", "inner")
    # Loại bỏ các bài tác giả đã trích dẫn trong giai đoạn huấn luyện (chỉ đo trích dẫn mới)
    .join(train_user_items.select("user_idx", "item_idx"), ["user_idx", "item_idx"], "left_anti")
)

# Nhóm đủ điều kiện: 35..150 bài ở tập train, 5..30 bài mới ở tập test (tránh homonym super-node).
# Lấy mẫu theo xxhash64(user_id): tất định, không thiên về người có nhiều đáp án.
test_counts = test_user_items.groupBy("user_id", "user_idx").agg(F.count("*").alias("n_test"))
train_counts = train_user_items.groupBy("user_idx").agg(F.count("*").alias("n_train"))
if ON_DATABRICKS:
    test_counts = test_counts.filter((F.col("n_test") >= 5) & (F.col("n_test") <= 30))
    train_counts = train_counts.filter((F.col("n_train") >= 35) & (F.col("n_train") <= 150))
else:
    test_counts = test_counts.filter(F.col("n_test") >= 1)

eval_users_list = (
    test_counts.join(train_counts, "user_idx", "inner")
    .orderBy(F.xxhash64("user_id"))
    .limit(N_EVAL_USERS)
    .select("user_id", "user_idx", "n_train", "n_test")
    .collect()
)
print(f"👥 Số nhà nghiên cứu trong tập đánh giá (U_eval): {len(eval_users_list)}")

eval_user_indices = [int(r["user_idx"]) for r in eval_users_list]

eval_pos_rows = (
    test_user_items.filter(F.col("user_idx").isin(eval_user_indices))
    .select("user_id", "item_id")
    .collect()
)
user_ground_truth: dict[str, set[str]] = {}
for r in eval_pos_rows:
    user_ground_truth.setdefault(r["user_id"], set()).add(r["item_id"])
print(f"🎯 Tổng số cặp kiểm thử (trích dẫn mới thực tế) của U_eval: {len(eval_pos_rows):,}")

eval_seeds_df = train_user_items.filter(F.col("user_idx").isin(eval_user_indices)).select(
    "user_id", "user_idx", F.col("item_id").alias("seed_id"), "rating"
)
user_train_seeds: dict[str, set[str]] = {}
n_seed_rows = 0
for r in eval_seeds_df.select("user_id", "seed_id").collect():
    user_train_seeds.setdefault(r["user_id"], set()).add(r["seed_id"])
    n_seed_rows += 1
print(f"📚 Tổng số bài báo hạt giống (lịch sử đọc S_u) của U_eval: {n_seed_rows:,}")

# 2. Tín hiệu đồ thị 1-hop: trích dẫn hai chiều từ tập hạt giống S_u trên đồ thị huấn luyện
seed_out_df = (
    eval_seeds_df.join(
        train_citations_df.select(F.col("src").alias("seed_id"), F.col("dst").alias("item_id")),
        "seed_id",
    )
    .groupBy("user_id", "item_id")
    .agg(F.sum("rating").alias("w_out"))
)
seed_in_df = (
    eval_seeds_df.join(
        train_citations_df.select(F.col("dst").alias("seed_id"), F.col("src").alias("item_id")),
        "seed_id",
    )
    .groupBy("user_id", "item_id")
    .agg(F.sum("rating").alias("w_in"))
)
seed_pairs_anti = eval_seeds_df.select("user_id", F.col("seed_id").alias("item_id"))
seed_1hop_df = (
    seed_out_df.join(seed_in_df, ["user_id", "item_id"], "outer")
    .na.fill({"w_out": 0.0, "w_in": 0.0})
    .withColumn("walk_1hop", F.col("w_out") + F.col("w_in"))
    .join(seed_pairs_anti, ["user_id", "item_id"], "left_anti")
    .join(als_items_distinct.select("item_id"), "item_id", "inner")
)

w_graph_cand = Window.partitionBy("user_id").orderBy(F.col("walk_1hop").desc(), F.col("item_id"))
user_graph_cands: dict[str, list[str]] = defaultdict(list)
for r in (
    seed_1hop_df.withColumn("rn", F.row_number().over(w_graph_cand))
    .filter(F.col("rn") <= RETRIEVE_GRAPH)
    .select("user_id", "item_id")
    .collect()
):
    user_graph_cands[r["user_id"]].append(r["item_id"])

# 3. Độ phổ biến trong tập train (vừa là nguồn retrieve, vừa là baseline Popularity)
max_seeds = max((len(s) for s in user_train_seeds.values()), default=0)
popular_items: list[str] = [
    r["item_id"]
    for r in train_user_items.groupBy("item_id")
    .agg(F.count("*").alias("item_pop"))
    .orderBy(F.col("item_pop").desc(), F.col("item_id"))
    .limit(RETRIEVE_POP + max_seeds)
    .collect()
]

# 4. ALS trên TOÀN BỘ danh mục: tải ma trận nhân tử item về driver (~373K × rank float32 ≈ 18 MB)
item_fac_pd = (
    als_recommender.item_factors_df.join(als_items_distinct, "item_idx", "inner")
    .select("item_id", "i_features")
    .toPandas()
)
catalog_item_ids: list[str] = item_fac_pd["item_id"].tolist()
item_matrix = np.array(item_fac_pd["i_features"].tolist(), dtype=np.float32)
item_row = {iid: i for i, iid in enumerate(catalog_item_ids)}
del item_fac_pd

user_idx_to_vec: dict[int, np.ndarray] = {
    int(r["user_idx"]): np.asarray(r["u_features"], dtype=np.float32)
    for r in als_recommender.user_factors_df.filter(F.col("user_idx").isin(eval_user_indices))
    .select("user_idx", "u_features")
    .collect()
}
print(f"🧮 Danh mục ALS: {len(catalog_item_ids):,} bài × rank {item_matrix.shape[1]}")

# 5. Retrieve: hợp top-N của từng nguồn, KHÔNG thêm đáp án
user_pool: dict[str, set[str]] = {}
user_als_score: dict[tuple[str, str], float] = {}
for r in eval_users_list:
    uid = r["user_id"]
    seeds = user_train_seeds.get(uid, set())
    pool: set[str] = set(user_graph_cands.get(uid, []))
    pool.update([iid for iid in popular_items if iid not in seeds][:RETRIEVE_POP])

    u_vec = user_idx_to_vec.get(int(r["user_idx"]))
    scores = item_matrix @ u_vec if u_vec is not None else None
    if scores is not None:
        k = min(len(scores), RETRIEVE_ALS + len(seeds))
        top_rows = np.argpartition(-scores, k - 1)[:k]
        top_rows = top_rows[np.argsort(-scores[top_rows])]
        pool.update(
            [catalog_item_ids[i] for i in top_rows if catalog_item_ids[i] not in seeds][
                :RETRIEVE_ALS
            ]
        )
    pool -= seeds
    user_pool[uid] = pool
    if scores is not None:
        for iid in pool:
            row = item_row.get(iid)
            if row is not None:
                user_als_score[(uid, iid)] = float(scores[row])

n_pool_pairs = sum(len(p) for p in user_pool.values())
print(
    f"📦 Tập ứng viên retrieve: {n_pool_pairs:,} cặp (u, i), trung bình {n_pool_pairs / max(1, len(user_pool)):.0f} bài/người"
)

# 6. Tín hiệu PPR 1-hop + 2-hop (Bibliographic Coupling) và metadata cho các cặp trong tập ứng viên
pool_pairs_df = spark.createDataFrame(
    [(u, i) for u, items in user_pool.items() for i in items],
    "user_id string, item_id string",
)

user_walk_1hop: dict[tuple[str, str], float] = {
    (r["user_id"], r["item_id"]): float(r["walk_1hop"])
    for r in seed_1hop_df.join(pool_pairs_df, ["user_id", "item_id"], "inner")
    .select("user_id", "item_id", "walk_1hop")
    .collect()
}

# 2-hop: seed -> ref <- item trên đồ thị huấn luyện. Ghép (user, item) với tham khảo của item trước, rồi khớp (user, ref)
seed_refs_df = (
    eval_seeds_df.join(
        train_citations_df.select(F.col("src").alias("seed_id"), F.col("dst").alias("ref_id")),
        "seed_id",
    )
    .groupBy("user_id", "ref_id")
    .agg(F.sum("rating").alias("ref_w"))
)
pool_refs_df = pool_pairs_df.join(
    train_citations_df.select(F.col("src").alias("item_id"), F.col("dst").alias("ref_id")),
    "item_id",
)
user_walk_2hop: dict[tuple[str, str], float] = {
    (r["user_id"], r["item_id"]): float(r["walk_2hop"])
    for r in pool_refs_df.join(seed_refs_df, ["user_id", "ref_id"], "inner")
    .groupBy("user_id", "item_id")
    .agg(F.sum("ref_w").alias("walk_2hop"))
    .collect()
}
print(f"🔗 Tín hiệu đồ thị: {len(user_walk_1hop):,} cặp 1-hop, {len(user_walk_2hop):,} cặp 2-hop")

pool_items_df = pool_pairs_df.select(F.col("item_id").alias("id")).distinct()
item_meta: dict[str, tuple[int | None, float]] = {
    r["id"]: (r["year"], float(r["global_pagerank"]))
    for r in papers_df.join(pool_items_df, "id", "inner")
    .select("id", F.col("year").cast("int").alias("year"))
    .join(global_pr_df, "id", "left")
    .na.fill({"global_pagerank": 0.0})
    .collect()
}

# 7. Chấm điểm ALS, PPR, Recency và chuẩn hóa Min-Max theo từng người trên [0, 1]
base_recency_year = SPLIT_YEAR - 6
recency_span = 5.0

user_cand_map: dict[str, list[dict]] = {}
for uid, pool in user_pool.items():
    raw_list = []
    for iid in pool:
        w1 = user_walk_1hop.get((uid, iid), 0.0)
        w2 = user_walk_2hop.get((uid, iid), 0.0)
        yr, g_pr = item_meta.get(iid, (None, 0.0))
        # PPR 2 bước: trích dẫn trực tiếp 1-hop (d=0.85), đồng tham khảo 2-hop (~d^2) và PageRank toàn cục
        raw_ppr = 0.85 * math.log1p(w1) + 0.45 * math.log1p(w2) + 500.0 * g_pr
        if yr is not None and base_recency_year <= yr < SPLIT_YEAR:
            rec_b = min(1.0, float(yr - base_recency_year) / recency_span)
        else:
            rec_b = 0.0
        raw_list.append(
            {
                "id": iid,
                "year": yr,
                "als_score": user_als_score.get((uid, iid), 0.0),
                "raw_ppr": raw_ppr,
                "recency_boost": rec_b,
            }
        )
    if not raw_list:
        continue
    min_a = min(x["als_score"] for x in raw_list)
    max_a = max(x["als_score"] for x in raw_list)
    min_p = min(x["raw_ppr"] for x in raw_list)
    max_p = max(x["raw_ppr"] for x in raw_list)
    for x in raw_list:
        x["als_norm"] = (x["als_score"] - min_a) / (max_a - min_a) if max_a > min_a else 0.0
        x["ppr_norm"] = (x["raw_ppr"] - min_p) / (max_p - min_p) if max_p > min_p else 0.0
    user_cand_map[uid] = raw_list

print(f"✅ Chấm điểm xong cho {len(user_cand_map)} nhà nghiên cứu trong {time.time() - t0:.1f}s")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5. Kết quả Ablation Study (2 Baseline + 4 Cấu hình, Full-Catalog)

# COMMAND ----------
TOP_K = 10
ABLATION_CONFIGS = [
    ("Exp 1: Graph-only (PPR)", 0.00, 1.00, 0.00),
    ("Exp 2: CF-only (ALS)", 1.00, 0.00, 0.00),
    ("Exp 3: Hybrid (ALS + PPR)", 0.70, 0.30, 0.00),
    ("Exp 4: Hybrid + Recency Boost", 0.65, 0.25, 0.10),
]


def rank_pool(rows: list[dict], alpha: float, beta: float, gamma: float) -> list[str]:
    ranked = sorted(
        rows,
        key=lambda r: (
            alpha * r["als_norm"] + beta * r["ppr_norm"] + gamma * r["recency_boost"],
            r["id"],
        ),
        reverse=True,
    )
    return [r["id"] for r in ranked[:TOP_K]]


eval_uids = [r["user_id"] for r in eval_users_list if r["user_id"] in user_ground_truth]
n_catalog = len(catalog_item_ids)

# Baseline Random: 10 bài ngẫu nhiên (seed cố định) từ danh mục, trừ S_u
rng = random.Random(42)
random_recs: dict[str, list[str]] = {}
for uid in eval_uids:
    seeds = user_train_seeds.get(uid, set())
    draw = rng.sample(range(n_catalog), min(n_catalog, TOP_K + len(seeds)))
    random_recs[uid] = [catalog_item_ids[i] for i in draw if catalog_item_ids[i] not in seeds][
        :TOP_K
    ]

# Baseline Popularity: 10 bài được trích nhiều nhất trong tập train, trừ S_u
popularity_recs = {
    uid: [iid for iid in popular_items if iid not in user_train_seeds.get(uid, set())][:TOP_K]
    for uid in eval_uids
}

all_recs: dict[str, dict[str, list[str]]] = {
    "Baseline: Random": random_recs,
    "Baseline: Popularity": popularity_recs,
}
weights_label = {"Baseline: Random": "—", "Baseline: Popularity": "—"}
for name, alpha, beta, gamma in ABLATION_CONFIGS:
    all_recs[name] = {
        uid: rank_pool(user_cand_map.get(uid, []), alpha, beta, gamma) for uid in eval_uids
    }
    weights_label[name] = f"({alpha:.2f}, {beta:.2f}, {gamma:.2f})"

ablation_summary = []
for name, recs in all_recs.items():
    metrics = evaluate_rankings(recs, user_ground_truth, k=TOP_K)
    ablation_summary.append(
        {
            "Experiment": name,
            "Weights (α, β, γ)": weights_label[name],
            f"Precision@{TOP_K}": round(metrics[f"precision@{TOP_K}"], 4),
            f"Recall@{TOP_K}": round(metrics[f"recall@{TOP_K}"], 4),
            f"NDCG@{TOP_K}": round(metrics[f"ndcg@{TOP_K}"], 4),
            f"HitRate@{TOP_K}": round(metrics[f"hit_rate@{TOP_K}"], 4),
        }
    )

expected_random_p = sum(
    len(user_ground_truth[u]) / max(1, n_catalog - len(user_train_seeds.get(u, set())))
    for u in eval_uids
) / max(1, len(eval_uids))
pool_recall = sum(
    len(user_ground_truth[u] & user_pool.get(u, set())) / len(user_ground_truth[u])
    for u in eval_uids
) / max(1, len(eval_uids))

print(
    f"\n📊 BẢNG KẾT QUẢ ABLATION STUDY (Top-{TOP_K} trên toàn bộ {n_catalog:,} bài, "
    f"N={len(eval_uids)} nhà nghiên cứu):"
)
print(
    f"| {'Cấu hình (Experiment)':<32} | {'Trọng số (α, β, γ)':<18} | "
    f"{'Precision@10':>12} | {'Recall@10':>10} | {'NDCG@10':>10} | {'HitRate@10':>10} |"
)
print(f"|{'-' * 34}|{'-' * 20}|{'-' * 14}|{'-' * 12}|{'-' * 12}|{'-' * 12}|")
for row in ablation_summary:
    print(
        f"| {row['Experiment']:<32} | {row['Weights (α, β, γ)']:<18} | "
        f"{row[f'Precision@{TOP_K}']:>12.4f} | {row[f'Recall@{TOP_K}']:>10.4f} | "
        f"{row[f'NDCG@{TOP_K}']:>10.4f} | {row[f'HitRate@{TOP_K}']:>10.4f} |"
    )
print(f"\n• Precision@{TOP_K} kỳ vọng của Random (giải tích): {expected_random_p:.6f}")
print(f"• Pool Recall (tỷ lệ đáp án lọt vào tập retrieve, trần của Exp 1–4): {pool_recall:.4f}")

# COMMAND ----------
# MAGIC %md
# MAGIC #### Kiểm định thống kê: Paired Bootstrap theo người dùng
# MAGIC Với $N = 150$ người, chênh lệch vài hit có thể chỉ là nhiễu. Lấy mẫu lại **người dùng** có hoàn lại
# MAGIC `B = 10.000` lần (cặp đôi: cùng một mẫu người cho cả hai cấu hình) và báo cáo chênh lệch trung bình của
# MAGIC NDCG@10 / P@10 kèm khoảng tin cậy 95%. Chênh lệch có ý nghĩa khi khoảng tin cậy **không chứa 0**.

# COMMAND ----------
from citation_network.utils.metrics import compute_ndcg_at_k, compute_precision_at_k

N_BOOTSTRAP = 10_000
per_user = {
    name: {
        "ndcg": np.array(
            [compute_ndcg_at_k(recs[u], user_ground_truth[u], TOP_K) for u in eval_uids]
        ),
        "precision": np.array(
            [compute_precision_at_k(recs[u], user_ground_truth[u], TOP_K) for u in eval_uids]
        ),
    }
    for name, recs in all_recs.items()
}

exp_names = [c[0] for c in ABLATION_CONFIGS]
COMPARISONS = [
    (exp_names[0], "Baseline: Popularity"),
    (exp_names[1], "Baseline: Popularity"),
    (exp_names[2], exp_names[1]),  # Hybrid vs ALS
    (exp_names[2], exp_names[0]),  # Hybrid vs PPR
    (exp_names[3], exp_names[2]),  # + Recency vs Hybrid
    (exp_names[0], exp_names[1]),  # PPR vs ALS
]

boot_rng = np.random.default_rng(42)
boot_idx = boot_rng.integers(0, len(eval_uids), size=(N_BOOTSTRAP, len(eval_uids)))

print(f"🔬 Paired bootstrap (B = {N_BOOTSTRAP:,}, N = {len(eval_uids)} người), CI 95%:")
print(
    f"| {'So sánh (A − B)':<62} | {'Metric':<12} | {'Δ trung bình':>12} | {'CI 95%':>21} | Kết luận |"
)
print(f"|{'-' * 64}|{'-' * 14}|{'-' * 14}|{'-' * 23}|{'-' * 10}|")
for a, b in COMPARISONS:
    for metric in ("ndcg", "precision"):
        diff = per_user[a][metric] - per_user[b][metric]
        boot_means = diff[boot_idx].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        verdict = "A > B" if lo > 0 else ("A < B" if hi < 0 else "≈ (nhiễu)")
        label = f"{a} − {b}"
        print(
            f"| {label:<62} | {metric + '@' + str(TOP_K):<12} | {diff.mean():>+12.4f} | "
            f"[{lo:>+9.4f}, {hi:>+9.4f}] | {verdict:<8} |"
        )

# COMMAND ----------
# MAGIC %md
# MAGIC ### 6. Minh họa Gợi ý Cá nhân hóa (Feature 1 Case Study)
# MAGIC Trình bày phân phối số lượt trúng của toàn bộ $U_{\text{eval}}$ ($N=150$), kèm bảng Top-10 của cấu hình **Exp 4 (Full Hybrid + Recency Boost)** cho nhà nghiên cứu đại diện trong nhóm có trích dẫn trúng (ghi rõ thứ hạng trong $150$ người).
# MAGIC Dấu `✅ HIT` nghĩa là nhà nghiên cứu thực sự trích dẫn bài đó từ `SPLIT_YEAR` trở đi.

# COMMAND ----------
exp4_name = ABLATION_CONFIGS[-1][0]
alpha, beta, gamma = ABLATION_CONFIGS[-1][1:]
exp4_recs = all_recs[exp4_name]
hits_per_user = {
    uid: sum(1 for iid in exp4_recs[uid] if iid in user_ground_truth[uid]) for uid in eval_uids
}

if hits_per_user:
    hit_dist: dict[int, int] = defaultdict(int)
    for h in hits_per_user.values():
        hit_dist[h] += 1
    print("📈 Phân phối số lượt trúng trong Top-10 (Exp 4):")
    for h in sorted(hit_dist):
        print(
            f"   • {h:>2} hit: {hit_dist[h]:>4} người ({hit_dist[h] / len(eval_uids) * 100:.1f}%)"
        )

    users_by_hits = sorted(eval_uids, key=lambda u: (hits_per_user[u], u))
    pos_users = [u for u in users_by_hits if hits_per_user[u] > 0]
    showcase_uids = []
    if pos_users:
        showcase_uids.append(
            ("Trung vị nhóm có hit (hạng 132/150)", pos_users[len(pos_users) // 2])
        )
        if pos_users[-1] != pos_users[len(pos_users) // 2]:
            showcase_uids.append(("Nhiều hit nhất mẫu đánh giá (hạng 150/150)", pos_users[-1]))
    else:
        showcase_uids.append(("Trung vị mẫu đánh giá", users_by_hits[len(users_by_hits) // 2]))

    for label, case_uid in showcase_uids:
        gt_set = user_ground_truth[case_uid]
        rows_by_id = {r["id"]: r for r in user_cand_map.get(case_uid, [])}
        ranked_demo = [rows_by_id[iid] for iid in exp4_recs[case_uid]]

        demo_ids = [r["id"] for r in ranked_demo]
        title_map = {
            r["id"]: (r["title"] or "Untitled")
            for r in papers_df.filter(F.col("id").isin(demo_ids)).select("id", "title").collect()
        }

        print(
            f"\n🎯 Case Study ({label}): Author ID {case_uid} · "
            f"{hits_per_user[case_uid]}/{TOP_K} hit · {len(gt_set)} trích dẫn mới thực tế ≥ {SPLIT_YEAR}"
        )
        print(
            "\n| Hạng | Trạng thái | Năm | Điểm Hybrid | ALS (norm) | PPR (norm) | Recency | ID Bài báo | Tiêu đề bài báo |"
        )
        print("|---:|:---:|---:|---:|---:|---:|---:|:---|:---|")
        for idx, r in enumerate(ranked_demo, start=1):
            final_s = alpha * r["als_norm"] + beta * r["ppr_norm"] + gamma * r["recency_boost"]
            hit_flag = "✅ HIT" if r["id"] in gt_set else "—"
            title_short = title_map.get(r["id"], "Untitled")[:75]
            print(
                f"| {idx:>2} | {hit_flag:<6} | {r['year'] or 'N/A'} | {final_s:>11.4f} | "
                f"{r['als_norm']:>10.4f} | {r['ppr_norm']:>10.4f} | "
                f"{r['recency_boost']:>7.4f} | {r['id']} | {title_short} |"
            )
