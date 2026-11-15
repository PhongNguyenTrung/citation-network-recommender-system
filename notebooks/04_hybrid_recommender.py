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
# MAGIC 4. **Thực nghiệm Ablation Study (4 Cấu hình)**:
# MAGIC    - So sánh định lượng `Precision@10`, `Recall@10`, `NDCG@10` và `HitRate@10` giữa:
# MAGIC      - **Exp 1**: Graph-only (`PPR`)
# MAGIC      - **Exp 2**: Collaborative Filtering-only (`ALS`)
# MAGIC      - **Exp 3**: Hybrid (`ALS + PPR`)
# MAGIC      - **Exp 4**: Full Hybrid (`ALS + PPR + Recency Boost`)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1. Khởi tạo môi trường & PySpark Session

# COMMAND ----------
import os
import sys
import time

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

from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.graph.pagerank import PageRankAnalyzer
from citation_network.recommender.als import ALSRecommender
from citation_network.recommender.hybrid import HybridRanker
from citation_network.utils.metrics import evaluate_rankings

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ or "connect" in type(spark).__module__
TARGET_SCHEMA = "workspace.default"
PAPERS_TABLE = f"{TARGET_SCHEMA}.papers"
CITATIONS_TABLE = f"{TARGET_SCHEMA}.citations"
PAGERANK_TABLE = f"{TARGET_SCHEMA}.global_pagerank"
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

    if spark.catalog.tableExists(PAGERANK_TABLE):
        print(f"📂 Đọc bảng PageRank đã tính sẵn: {PAGERANK_TABLE}")
        global_pr_df = spark.table(PAGERANK_TABLE).select("id", "global_pagerank")
    else:
        print("ℹ️ Chưa có bảng global_pagerank, tính nhanh PageRank (5 vòng lặp)...")
        pr_analyzer = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
        global_pr_df = pr_analyzer.run_global_pagerank(max_iter=5).select("id", "global_pagerank")

    # Cấu hình cho dữ liệu thật DBLP V12 (4.9M bài, 45.5M cạnh)
    SPLIT_YEAR = 2018
    MIN_USER_INTERACTIONS = 35
    MIN_ITEM_INTERACTIONS = 35
    ALS_RANK = 12
    ALS_MAX_ITER = 8
    N_EVAL_USERS = 150
    NEGATIVES_PER_USER = 150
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

    pr_analyzer = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df)
    global_pr_df = pr_analyzer.run_global_pagerank(max_iter=5).select("id", "global_pagerank")

    SPLIT_YEAR = 2021
    MIN_USER_INTERACTIONS = 2
    MIN_ITEM_INTERACTIONS = 2
    ALS_RANK = 8
    ALS_MAX_ITER = 5
    N_EVAL_USERS = 30
    NEGATIVES_PER_USER = 50

# Gắn năm xuất bản cho cả src và dst của mỗi cạnh trích dẫn
paper_years = papers_df.filter(F.col("year").isNotNull()).select(
    F.col("id"), F.col("year").cast("int").alias("year")
)

edges_with_year = (
    citations_df.join(
        paper_years.select(F.col("id").alias("src"), F.col("year").alias("src_year")),
        "src",
        "inner",
    ).join(
        paper_years.select(F.col("id").alias("dst"), F.col("year").alias("dst_year")),
        "dst",
        "inner",
    )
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
print(f"⏱️ Phân chia Temporal Split (SPLIT_YEAR = {SPLIT_YEAR}) hoàn tất trong {time.time() - t0:.1f}s:")
print(f"   • Cạnh huấn luyện (< {SPLIT_YEAR}): {n_train_edges:,}")
print(f"   • Cạnh kiểm thử   (≥ {SPLIT_YEAR} → < {SPLIT_YEAR}): {n_test_edges:,}")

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
    print(f"♻️ Tái sử dụng bảng ALS đã huấn luyện: {INTERACTIONS_TABLE}, {USER_FACTORS_TABLE}, {ITEM_FACTORS_TABLE}")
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

print(f"📊 Ma trận tương tác lõi ALS (ngưỡng ≥ {MIN_USER_INTERACTIONS}, tổng bước 3: {time.time() - t0:.1f}s):")
print(f"   • Số cặp tương tác (user, item): {n_interactions:,}")
print(f"   • Số tác giả (users):            {n_als_users:,}")
print(f"   • Số bài báo (items):            {n_als_items:,}")
print(f"   • Ước lượng kích thước nhân tử:  {est_model_mb:.1f} MB @ rank={ALS_RANK} (Giới hạn Serverless: 100 MB)")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4. Thực nghiệm Ablation Study & Đánh giá Định lượng (Precision@10, Recall@10, NDCG@10)
# MAGIC
# MAGIC #### Phương pháp xây dựng Tập Ứng viên & Chấm điểm Đa nhân tố
# MAGIC Với mỗi nhà nghiên cứu kiểm thử $u \in U_{\text{eval}}$ (có mặt trong tập huấn luyện và có ít nhất 5 trích dẫn mới trong giai đoạn `≥ SPLIT_YEAR`):
# MAGIC 1. **Lịch sử đọc hạt giống ($S_u$)**: tập các bài báo $u$ đã trích dẫn trước `SPLIT_YEAR`.
# MAGIC 2. **Tập đáp án kiểm thử ($T_u$)**: tập các bài báo $u$ trích dẫn lần đầu từ `SPLIT_YEAR` trở đi (`T_u ∩ S_u = ∅`).
# MAGIC 3. **Tập ứng viên đánh giá ($C_u$)**: hợp của:
# MAGIC    - Các bài báo lân cận trên đồ thị trích dẫn (đồng trích dẫn hoặc được trích dẫn trực tiếp từ $S_u$),
# MAGIC    - Các bài báo kiểm thử thực tế $T_u$ và các mẫu âm (negative samples) lấy ngẫu nhiên từ danh mục bài báo hoạt động (theo giao thức *Sampled Ranking Evaluation* chuẩn trong các bài báo KDD/SIGIR).
# MAGIC 4. **Ba thành phần điểm số trên mỗi cặp $(u, i) \in C_u$**:
# MAGIC    - $\widetilde{S}_{\text{PPR}}(u, i)$: Xác suất lan truyền ngẫu nhiên từ tập hạt giống $S_u$ qua cấu trúc đồ thị trích dẫn kết hợp với điểm uy tín toàn cục `global_pagerank`.
# MAGIC    - $\widetilde{S}_{\text{ALS}}(u, i)$: Điểm tích vô hướng vector ẩn từ `ALSRecommender.score_candidates()` (`model.transform`).
# MAGIC    - $\text{RecencyBoost}(i)$: Hệ số ưu tiên bài báo mới xuất bản trong cửa sổ trích dẫn tích cực (`[SPLIT_YEAR - 6, SPLIT_YEAR - 1]`).

# COMMAND ----------
t0 = time.time()

# 1. Trích xuất tác giả của các bài báo chỉ trong giai đoạn kiểm thử (>= SPLIT_YEAR)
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
        F.coalesce(F.col("a.id").cast("string"), F.lower(F.trim(F.col("a.name")))).alias("user_id"),
    )
    .filter(F.col("user_id").isNotNull() & (F.col("user_id") != ""))
)

# Lịch sử huấn luyện của các user trong lõi ALS
train_user_items = train_interactions_df.select("user_id", "user_idx", "item_id", "item_idx", "rating")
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

# Chọn nhóm nhà nghiên cứu đánh giá có quy mô lịch sử thực tế (35..150 bài ở tập train, 5..30 bài mới ở tập test)
# để tránh các tên tác giả trùng nhau (homonym super-nodes có hàng chục nghìn trích dẫn)
if ON_DATABRICKS:
    eval_users_query = (
        test_user_items.groupBy("user_id", "user_idx")
        .agg(F.count("*").alias("n_test"))
        .filter((F.col("n_test") >= 5) & (F.col("n_test") <= 30))
        .join(
            train_user_items.groupBy("user_idx")
            .agg(F.count("*").alias("n_train"))
            .filter((F.col("n_train") >= 35) & (F.col("n_train") <= 150)),
            "user_idx",
            "inner",
        )
        .orderBy(F.col("n_test").desc(), F.col("n_train").desc())
        .limit(N_EVAL_USERS)
        .select("user_id", "user_idx", "n_train", "n_test")
    )
else:
    eval_users_query = (
        test_user_items.groupBy("user_id", "user_idx")
        .agg(F.count("*").alias("n_test"))
        .filter(F.col("n_test") >= 1)
        .join(
            train_user_items.groupBy("user_idx").agg(F.count("*").alias("n_train")),
            "user_idx",
            "inner",
        )
        .orderBy(F.col("n_test").desc(), F.col("n_train").desc())
        .limit(N_EVAL_USERS)
        .select("user_id", "user_idx", "n_train", "n_test")
    )

eval_users_list = eval_users_query.collect()
print(f"👥 Số nhà nghiên cứu trong tập đánh giá (U_eval): {len(eval_users_list)}")

eval_user_indices = [int(r["user_idx"]) for r in eval_users_list]

eval_pos_rows = (
    test_user_items.filter(F.col("user_idx").isin(eval_user_indices))
    .select("user_id", "user_idx", "item_id", "item_idx")
    .collect()
)
print(f"🎯 Tổng số cặp kiểm thử (ground-truth test citations) của U_eval: {len(eval_pos_rows):,}")

user_ground_truth: dict[str, set[str]] = {}
for r in eval_pos_rows:
    user_ground_truth.setdefault(r["user_id"], set()).add(r["item_id"])

# Lịch sử đọc (seeds) của U_eval: thu thập về bộ nhớ (~10.000 dòng cho 150 nhà nghiên cứu)
eval_seed_rows = (
    train_user_items.filter(F.col("user_idx").isin(eval_user_indices))
    .select("user_id", "user_idx", "item_id", "item_idx", "rating")
    .collect()
)
user_train_seeds: dict[str, set[str]] = {}
for r in eval_seed_rows:
    user_train_seeds.setdefault(r["user_id"], set()).add(r["item_id"])
print(f"📚 Tổng số bài báo hạt giống (training seeds) của U_eval: {len(eval_seed_rows):,}")

# 2. Sinh tín hiệu lan truyền đồ thị (1-hop trích dẫn 2 chiều từ tập hạt giống S_u)
eval_seeds_df = train_user_items.filter(F.col("user_idx").isin(eval_user_indices)).select(
    "user_id", "user_idx", F.col("item_id").alias("seed_id"), "rating"
)

seed_out_df = (
    eval_seeds_df.join(
        citations_df.select(F.col("src").alias("seed_id"), F.col("dst").alias("item_id")),
        "seed_id",
    )
    .groupBy("user_id", "item_id")
    .agg(F.sum("rating").alias("w_out"))
)
seed_in_df = (
    eval_seeds_df.join(
        citations_df.select(F.col("dst").alias("seed_id"), F.col("src").alias("item_id")),
        "seed_id",
    )
    .groupBy("user_id", "item_id")
    .agg(F.sum("rating").alias("w_in"))
)

# Lấy top ứng viên đồ thị 1-hop cho mỗi user (loại bỏ các bài đã có trong tập hạt giống huấn luyện S_u trước khi xếp hạng!)
seed_pairs_anti = eval_seeds_df.select("user_id", F.col("seed_id").alias("item_id"))
seed_1hop_df = (
    seed_out_df.join(seed_in_df, ["user_id", "item_id"], "outer")
    .na.fill({"w_out": 0.0, "w_in": 0.0})
    .withColumn("walk_1hop", F.col("w_out") + F.col("w_in"))
    .join(seed_pairs_anti, ["user_id", "item_id"], "left_anti")
    .join(als_items_distinct, "item_id", "inner")
)

w_graph_cand = Window.partitionBy("user_id").orderBy(F.col("walk_1hop").desc())
graph_cand_rows = (
    seed_1hop_df.withColumn("rn", F.row_number().over(w_graph_cand))
    .filter(F.col("rn") <= 25)
    .select("user_id", "item_id", "item_idx", "walk_1hop")
    .collect()
)
print(f"🕸️ Đã trích xuất {len(graph_cand_rows):,} ứng viên lân cận đồ thị (1-hop) cho U_eval")

# 3. Lấy 300 bài báo phổ biến trong tập huấn luyện làm bể mẫu âm (negative pool)
popular_item_rows = (
    train_user_items.groupBy("item_id", "item_idx")
    .agg(F.count("*").alias("item_pop"))
    .orderBy(F.col("item_pop").desc())
    .limit(300)
    .collect()
)
popular_items_list = [(r["item_id"], int(r["item_idx"])) for r in popular_item_rows]
item_id_to_idx: dict[str, int] = {r["item_id"]: int(r["item_idx"]) for r in popular_item_rows}
for r in eval_pos_rows:
    item_id_to_idx[r["item_id"]] = int(r["item_idx"])
for r in graph_cand_rows:
    item_id_to_idx[r["item_id"]] = int(r["item_idx"])

# Tổng hợp tập ứng viên C_u cho từng nhà nghiên cứu (gồm ứng viên đồ thị + đáp án test + mẫu âm)
import hashlib
from collections import defaultdict

user_walk_1hop: dict[tuple[str, str], float] = {}
user_cand_ids: dict[str, set[str]] = defaultdict(set)

for r in graph_cand_rows:
    uid, iid = r["user_id"], r["item_id"]
    if iid not in user_train_seeds.get(uid, set()):
        user_cand_ids[uid].add(iid)
        user_walk_1hop[(uid, iid)] = float(r["walk_1hop"])

for r in eval_pos_rows:
    uid, iid = r["user_id"], r["item_id"]
    if iid not in user_train_seeds.get(uid, set()):
        user_cand_ids[uid].add(iid)

for r in eval_users_list:
    uid = r["user_id"]
    seeds = user_train_seeds.get(uid, set())
    # Lấy mẫu âm tất định theo hash(uid, iid)
    negs = [iid for iid, _ in popular_items_list if iid not in seeds and iid not in user_cand_ids[uid]]
    negs.sort(key=lambda iid: hashlib.md5(f"{uid}:{iid}".encode()).hexdigest())
    for iid in negs[:NEGATIVES_PER_USER]:
        user_cand_ids[uid].add(iid)

all_cand_item_ids = list({iid for cands in user_cand_ids.values() for iid in cands})
all_cand_item_indices = list({item_id_to_idx[iid] for iid in all_cand_item_ids if iid in item_id_to_idx})
print(f"📦 Tổng số bài báo ứng viên duy nhất cần chấm điểm: {len(all_cand_item_ids):,}")

# Tính đầy đủ tín hiệu PPR 1-hop + 2-hop (Bibliographic Coupling: chung tài liệu tham khảo với S_u)
# cho TẤT CẢ các bài ứng viên trong all_cand_item_ids (không bị cắt cụt ở top 25!)
cand_1hop_all_rows = (
    seed_1hop_df.filter(F.col("item_id").isin(all_cand_item_ids))
    .select("user_id", "item_id", "walk_1hop")
    .collect()
)
for r in cand_1hop_all_rows:
    user_walk_1hop[(r["user_id"], r["item_id"])] = float(r["walk_1hop"])

# 2-hop Bibliographic Coupling: seed_id -> ref_id <- item_id
seed_refs_df = eval_seeds_df.join(
    citations_df.select(F.col("src").alias("seed_id"), F.col("dst").alias("ref_id")),
    "seed_id",
).select("user_id", "ref_id", "rating")

cand_refs_df = citations_df.filter(F.col("src").isin(all_cand_item_ids)).select(
    F.col("src").alias("item_id"), F.col("dst").alias("ref_id")
)

bib_coupling_rows = (
    seed_refs_df.join(cand_refs_df, "ref_id", "inner")
    .groupBy("user_id", "item_id")
    .agg(F.sum("rating").alias("walk_2hop"))
    .collect()
)
user_walk_2hop: dict[tuple[str, str], float] = {
    (r["user_id"], r["item_id"]): float(r["walk_2hop"]) for r in bib_coupling_rows
}
print(f"🔗 Đã tính {len(bib_coupling_rows):,} liên kết đồng tham khảo 2-hop (Bibliographic Coupling)")

# 4. Tải vector nhân tử ALS của 150 users và các bài báo ứng viên + metadata (PageRank, Year)
u_factor_rows = (
    als_recommender.user_factors_df.filter(F.col("user_idx").isin(eval_user_indices))
    .select("user_idx", "u_features")
    .collect()
)
user_idx_to_vec: dict[int, list[float]] = {
    int(r["user_idx"]): [float(x) for x in r["u_features"]] for r in u_factor_rows
}
user_id_to_idx: dict[str, int] = {r["user_id"]: int(r["user_idx"]) for r in eval_users_list}

if ON_DATABRICKS and "id" in spark.table(ITEM_FACTORS_TABLE).columns:
    i_tbl_raw = spark.table(ITEM_FACTORS_TABLE)
    i_feat_col = "i_features" if "i_features" in i_tbl_raw.columns else "features"
    i_factor_rows_by_id = (
        i_tbl_raw.filter(F.col("id").isin(all_cand_item_ids))
        .select(F.col("id").alias("item_id"), F.col(i_feat_col).alias("i_features"))
        .collect()
    )
    item_id_to_vec: dict[str, list[float]] = {
        r["item_id"]: [float(x) for x in r["i_features"]] for r in i_factor_rows_by_id
    }
else:
    i_factor_rows = (
        als_recommender.item_factors_df.filter(F.col("item_idx").isin(all_cand_item_indices))
        .select("item_idx", "i_features")
        .collect()
    )
    idx_vec = {int(r["item_idx"]): [float(x) for x in r["i_features"]] for r in i_factor_rows}
    item_id_to_vec = {
        iid: idx_vec[idx] for iid, idx in item_id_to_idx.items() if idx in idx_vec
    }

meta_rows = (
    papers_df.filter(F.col("id").isin(all_cand_item_ids))
    .select("id", F.col("year").cast("int").alias("year"))
    .join(global_pr_df, "id", "left")
    .na.fill({"global_pagerank": 0.0})
    .collect()
)
item_meta: dict[str, tuple[int | None, float]] = {
    r["id"]: (r["year"], float(r["global_pagerank"])) for r in meta_rows
}

# 5. Chấm điểm ALS, PPR và Recency cho từng cặp (u, i) và chuẩn hóa Min-Max trên đoạn [0, 1]
base_recency_year = SPLIT_YEAR - 6
recency_span = 5.0

user_cand_map: dict[str, list[dict]] = defaultdict(list)
total_scored_pairs = 0

for uid, cand_set in user_cand_ids.items():
    u_idx = user_id_to_idx.get(uid)
    u_vec = user_idx_to_vec.get(u_idx, []) if u_idx is not None else []
    raw_list = []
    for iid in cand_set:
        i_vec = item_id_to_vec.get(iid, [])
        als_s = sum(a * b for a, b in zip(u_vec, i_vec)) if (u_vec and i_vec) else 0.0
        w1 = user_walk_1hop.get((uid, iid), 0.0)
        w2 = user_walk_2hop.get((uid, iid), 0.0)
        yr, g_pr = item_meta.get(iid, (None, 0.0))
        import math

        # Điểm PPR 2 bước: kết hợp trích dẫn trực tiếp 1-hop (d=0.85), đồng tham khảo 2-hop (d^2) và PageRank toàn cục
        raw_ppr = 0.85 * math.log1p(w1) + 0.45 * math.log1p(w2) + 500.0 * g_pr
        if yr is not None and base_recency_year <= yr < SPLIT_YEAR:
            rec_b = min(1.0, float(yr - base_recency_year) / recency_span)
        else:
            rec_b = 0.0
        raw_list.append(
            {
                "user_id": uid,
                "id": iid,
                "year": yr,
                "als_score": als_s,
                "raw_ppr": raw_ppr,
                "recency_boost": rec_b,
            }
        )

    if raw_list:
        min_a = min(x["als_score"] for x in raw_list)
        max_a = max(x["als_score"] for x in raw_list)
        min_p = min(x["raw_ppr"] for x in raw_list)
        max_p = max(x["raw_ppr"] for x in raw_list)
        for x in raw_list:
            x["als_norm"] = (x["als_score"] - min_a) / (max_a - min_a) if max_a > min_a else 0.0
            x["ppr_norm"] = (x["raw_ppr"] - min_p) / (max_p - min_p) if max_p > min_p else 0.0
        user_cand_map[uid] = raw_list
        total_scored_pairs += len(raw_list)

print(
    f"✅ Đã chấm điểm {total_scored_pairs:,} cặp ứng viên cho {len(user_ground_truth)} nhà nghiên cứu trong {time.time() - t0:.1f}s"
)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5. Kết quả Ablation Study (4 Cấu hình)

# COMMAND ----------
TOP_K = 10
ABLATION_CONFIGS = [
    ("Exp 1: Graph-only (PPR)", 0.00, 1.00, 0.00),
    ("Exp 2: CF-only (ALS)", 1.00, 0.00, 0.00),
    ("Exp 3: Hybrid (ALS + PPR)", 0.70, 0.30, 0.00),
    ("Exp 4: Hybrid + Recency Boost", 0.65, 0.25, 0.10),
]

ablation_summary = []
for name, alpha, beta, gamma in ABLATION_CONFIGS:
    user_recs: dict[str, list[str]] = {}
    for uid, rows in user_cand_map.items():
        ranked = sorted(
            rows,
            key=lambda r: alpha * float(r["als_norm"])
            + beta * float(r["ppr_norm"])
            + gamma * float(r["recency_boost"]),
            reverse=True,
        )
        user_recs[uid] = [r["id"] for r in ranked[:TOP_K]]

    metrics = evaluate_rankings(user_recs, user_ground_truth, k=TOP_K)
    ablation_summary.append(
        {
            "Experiment": name,
            "Weights (α, β, γ)": f"({alpha:.2f}, {beta:.2f}, {gamma:.2f})",
            f"Precision@{TOP_K}": round(metrics[f"precision@{TOP_K}"], 4),
            f"Recall@{TOP_K}": round(metrics[f"recall@{TOP_K}"], 4),
            f"NDCG@{TOP_K}": round(metrics[f"ndcg@{TOP_K}"], 4),
            f"HitRate@{TOP_K}": round(metrics[f"hit_rate@{TOP_K}"], 4),
        }
    )

print(f"\n📊 BẢNG KẾT QUẢ ABLATION STUDY (Top-{TOP_K}, N={len(user_ground_truth)} nhà nghiên cứu):")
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

# COMMAND ----------
# MAGIC %md
# MAGIC ### 6. Minh họa Gợi ý Cá nhân hóa (Feature 1 Case Study)
# MAGIC Hiển thị danh sách Top-10 bài báo được gợi ý bởi cấu hình **Exp 4 (Full Hybrid + Recency Boost)**
# MAGIC cho một nhà nghiên cứu tiêu biểu trong tập kiểm thử, kèm dấu `✅ HIT` nếu nhà nghiên cứu thực sự
# MAGIC trích dẫn bài báo đó trong tương lai (`≥ SPLIT_YEAR`).

# COMMAND ----------
if user_cand_map:
    # Chọn nhà nghiên cứu có số lượt trúng (hits) minh họa rõ nhất
    alpha, beta, gamma = 0.65, 0.25, 0.10
    best_uid = max(
        user_cand_map.keys(),
        key=lambda u: sum(
            1
            for r in sorted(
                user_cand_map[u],
                key=lambda x: alpha * float(x["als_norm"])
                + beta * float(x["ppr_norm"])
                + gamma * float(x["recency_boost"]),
                reverse=True,
            )[:TOP_K]
            if r["id"] in user_ground_truth.get(u, set())
        ),
    )

    gt_set = user_ground_truth.get(best_uid, set())
    ranked_demo = sorted(
        user_cand_map[best_uid],
        key=lambda r: alpha * float(r["als_norm"])
        + beta * float(r["ppr_norm"])
        + gamma * float(r["recency_boost"]),
        reverse=True,
    )[:TOP_K]

    demo_ids = [r["id"] for r in ranked_demo]
    title_rows = (
        papers_df.filter(F.col("id").isin(demo_ids)).select("id", "title", "venue").collect()
    )
    title_map = {r["id"]: (r["title"] or "Untitled") for r in title_rows}

    print(f"🎯 Case Study Researcher ID: {best_uid} (Số bài trích dẫn mới thực tế ≥ {SPLIT_YEAR}: {len(gt_set)})")
    print(f"\n| Hạng | Trạng thái | Năm | Điểm Hybrid | ALS (norm) | PPR (norm) | Recency | Tiêu đề bài báo |")
    print("|---:|:---:|---:|---:|---:|---:|---:|:---|")
    for idx, r in enumerate(ranked_demo, start=1):
        final_s = (
            alpha * float(r["als_norm"])
            + beta * float(r["ppr_norm"])
            + gamma * float(r["recency_boost"])
        )
        hit_flag = "✅ HIT" if r["id"] in gt_set else "—"
        title_short = title_map.get(r["id"], "Untitled")[:75]
        print(
            f"| {idx:>2} | {hit_flag:<6} | {r['year'] or 'N/A'} | {final_s:>11.4f} | "
            f"{float(r['als_norm']):>10.4f} | {float(r['ppr_norm']):>10.4f} | "
            f"{float(r['recency_boost']):>7.4f} | {title_short} |"
        )
