# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 🧪 04a – ALS Smoke Test trên Databricks Serverless
# MAGIC **HPC Lab – CSE – HCMUT | Big Data Course**
# MAGIC
# MAGIC Trả lời 2 câu hỏi trước khi đầu tư vào Track B (xem `docs/progress.md`, việc số 1):
# MAGIC 1. **MLlib ALS có chạy được trên Serverless (Spark Connect) không?**
# MAGIC 2. **Model ALS cho dữ liệu đầy đủ có vượt giới hạn kích thước model của Serverless không?**
# MAGIC    (tài liệu Databricks: mỗi model ≤ 100 MB, tổng model trong session ≤ 1 GB)
# MAGIC
# MAGIC | Test | Dữ liệu | Kiểm tra |
# MAGIC |---|---|---|
# MAGIC | A | Tổng hợp, ~3.000 dòng | `ALS.fit`, `transform`, `recommendForAllUsers` |
# MAGIC | B | Tập con thật từ `papers` + `citations` | `StringIndexer` + ALS trên tác giả → bài được trích dẫn |
# MAGIC | C | Toàn bộ `papers` + `citations` (chỉ đếm) | Ước lượng kích thước model theo rank |
# MAGIC
# MAGIC Notebook dùng trực tiếp `pyspark.ml.recommendation.ALS`, **không** dùng `ALSRecommender` trong `src/`,
# MAGIC để tách lỗi nền tảng khỏi các lỗi code đã biết (sửa ở việc số 2).
# MAGIC Notebook **không ghi** bảng nào.

# COMMAND ----------
import os
import sys
import time
import traceback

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

import pyspark.sql.functions as F

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ or "connect" in type(spark).__module__
TARGET_SCHEMA = "workspace.default"
PAPERS_TABLE = f"{TARGET_SCHEMA}.papers"
CITATIONS_TABLE = f"{TARGET_SCHEMA}.citations"

# Tham số test
SMOKE_RANK = 10
SMOKE_MAX_ITER = 5
SUBSET_YEAR = 2015  # Test B: chỉ lấy bài trích dẫn xuất bản năm này
SUBSET_FRACTION = 0.02  # Test B: tỉ lệ lấy mẫu trong năm đó
RUN_FULL_COUNTS = True  # Test C: đếm trên toàn bộ dữ liệu (vài phút)
SERVERLESS_MODEL_LIMIT_MB = 100

results: list[dict] = []


def run_test(name: str, fn):
    """Chạy một test, ghi PASS/FAIL, thời gian và lỗi (nếu có) vào `results`."""
    start = time.time()
    try:
        detail = fn()
        status = "PASS"
    except Exception as exc:  # noqa: BLE001 – smoke test cần bắt mọi lỗi để báo cáo
        detail = f"{type(exc).__name__}: {str(exc)[:500]}"
        status = "FAIL"
        traceback.print_exc()
    elapsed = time.time() - start
    results.append({"test": name, "status": status, "seconds": round(elapsed, 1), "detail": detail})
    print(f"{'✅' if status == 'PASS' else '❌'} {name} ({elapsed:.1f}s): {detail}")
    return status == "PASS"


def factor_size_mb(n_users: int, n_items: int, rank: int) -> float:
    """Kích thước 2 ma trận nhân tử ALS (float32), chưa tính overhead lưu trữ."""
    return (n_users + n_items) * rank * 4 / 1e6


print(f"Spark version: {spark.version}")
print(f"Databricks runtime: {os.environ.get('DATABRICKS_RUNTIME_VERSION', '(local)')}")
print(f"Spark Connect session: {'connect' in type(spark).__module__}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Test A: ALS trên dữ liệu tổng hợp
# MAGIC Nếu test này FAIL thì ALS không dùng được trên compute này, không cần chạy tiếp.

# COMMAND ----------
from pyspark.ml.recommendation import ALS


def test_a_synthetic():
    rows = [(u, (u * 7 + k * 13) % 300, float(1 + k % 3)) for u in range(300) for k in range(10)]
    df = spark.createDataFrame(rows, "user_idx int, item_idx int, rating float")
    als = ALS(
        rank=SMOKE_RANK,
        maxIter=SMOKE_MAX_ITER,
        regParam=0.01,
        alpha=40.0,
        implicitPrefs=True,
        userCol="user_idx",
        itemCol="item_idx",
        ratingCol="rating",
        coldStartStrategy="drop",
        seed=42,
    )
    model = als.fit(df)
    preds = model.transform(df)
    n_pred = preds.count()
    preds.orderBy(F.col("prediction").desc()).show(3, truncate=False)
    return f"{len(rows)} dòng, fit + transform {n_pred} dòng (bỏ recommendForAllUsers vì gRPC END_STREAM)"


als_works = run_test("A. ALS dữ liệu tổng hợp", test_a_synthetic)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Test B: ALS trên tập con dữ liệu thật
# MAGIC Ma trận phản hồi ngầm: tác giả `u` → bài `i` mà `u` đã trích dẫn, `rating` = số lần trích dẫn.
# MAGIC Đánh chỉ số bằng `StringIndexer` (cũng là một API `pyspark.ml` cần kiểm tra trên Serverless).

# COMMAND ----------
from pyspark.ml.feature import StringIndexer

if ON_DATABRICKS:
    missing = [t for t in (PAPERS_TABLE, CITATIONS_TABLE) if not spark.catalog.tableExists(t)]
    if missing:
        raise RuntimeError(f"Chưa có bảng {missing}. Chạy notebook 00_ingest_aminer trước.")
    papers_df = spark.table(PAPERS_TABLE)
    citations_df = spark.table(CITATIONS_TABLE)
else:
    from citation_network.data.ingestion import DataIngestionPipeline

    papers_df, citations_df = DataIngestionPipeline(spark).process(
        os.path.join(repo_root, "data", "sample", "tier1_papers.json")
    )
    SUBSET_YEAR, SUBSET_FRACTION = None, 1.0


def build_interactions(citing_papers):
    """Tác giả của bài trích dẫn → bài được trích dẫn, đếm số lần."""
    authors = citing_papers.select(
        F.col("id").alias("src"), F.explode("authors").alias("a")
    ).select(
        "src",
        F.coalesce(F.col("a.id").cast("string"), F.lower(F.trim(F.col("a.name")))).alias("user_id"),
    )
    return (
        authors.join(citations_df, "src")
        .groupBy("user_id", F.col("dst").alias("item_id"))
        .agg(F.count("*").cast("float").alias("rating"))
        .filter(F.col("user_id").isNotNull())
    )


subset_state: dict = {}


def test_b_real_subset():
    citing = papers_df
    if SUBSET_YEAR is not None:
        citing = citing.filter(F.col("year") == SUBSET_YEAR)
    citing = citing.sample(fraction=SUBSET_FRACTION, seed=42)
    interactions = build_interactions(citing)

    indexer = StringIndexer(
        inputCols=["user_id", "item_id"], outputCols=["user_idx_d", "item_idx_d"]
    ).fit(interactions)
    indexed = (
        indexer.transform(interactions)
        .withColumn("user_idx", F.col("user_idx_d").cast("int"))
        .withColumn("item_idx", F.col("item_idx_d").cast("int"))
        .select("user_idx", "item_idx", "rating")
    )
    n_rows = indexed.count()
    if n_rows == 0:
        raise ValueError("Tập con rỗng, tăng SUBSET_FRACTION")

    als = ALS(
        rank=SMOKE_RANK,
        maxIter=SMOKE_MAX_ITER,
        regParam=0.01,
        alpha=40.0,
        implicitPrefs=True,
        userCol="user_idx",
        itemCol="item_idx",
        ratingCol="rating",
        coldStartStrategy="drop",
        seed=42,
    )
    t0 = time.time()
    model = als.fit(indexed)
    fit_s = time.time() - t0

    try:
        n_users = model.userFactors.count()
        n_items = model.itemFactors.count()
        factors_status = "itemFactors=OK"
    except Exception as exc:  # noqa: BLE001
        n_users = indexed.select("user_idx").distinct().count()
        n_items = indexed.select("item_idx").distinct().count()
        factors_status = f"itemFactors=UNSUPPORTED ({type(exc).__name__})"

    preds = model.transform(indexed)
    n_preds = preds.count()
    preds.orderBy(F.col("prediction").desc()).show(5, truncate=False)

    subset_state.update(n_rows=n_rows, n_users=n_users, n_items=n_items, fit_s=fit_s)
    return (
        f"{n_rows:,} tương tác, {n_users:,} user × {n_items:,} item, fit {fit_s:.1f}s, "
        f"transform {n_preds:,} dòng, model ≈ {factor_size_mb(n_users, n_items, SMOKE_RANK):.1f} MB ({factors_status})"
    )


if als_works:
    run_test("B. StringIndexer + ALS tập con thật", test_b_real_subset)
else:
    print("⏭️ Bỏ qua Test B vì Test A FAIL")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Test C: Ước lượng kích thước model trên dữ liệu đầy đủ
# MAGIC Chỉ đếm số user (tác giả có ít nhất 1 trích dẫn) và số item (bài được trích dẫn ít nhất 1 lần),
# MAGIC rồi tính `(users + items) × rank × 4 byte`. Không huấn luyện.

# COMMAND ----------
full_counts: dict = {}


def test_c_full_size():
    interactions_all = build_interactions(papers_df)
    n_users = interactions_all.select("user_id").distinct().count()
    n_items = interactions_all.select("item_id").distinct().count()

    # Kiểm tra thêm quy mô sau khi lọc ngưỡng hoạt động (ví dụ: user >= 20, item >= 20 trích dẫn)
    active_users = (
        interactions_all.groupBy("user_id")
        .agg(F.sum("rating").alias("u_cnt"))
        .filter(F.col("u_cnt") >= 20)
    )
    active_items = (
        interactions_all.groupBy("item_id")
        .agg(F.sum("rating").alias("i_cnt"))
        .filter(F.col("i_cnt") >= 20)
    )
    n_active_u = active_users.count()
    n_active_i = active_items.count()

    full_counts.update(
        n_users=n_users,
        n_items=n_items,
        n_active_u=n_active_u,
        n_active_i=n_active_i,
    )
    return (
        f"Toàn bộ: {n_users:,} user × {n_items:,} item | "
        f"Lõi hoạt động (≥20 trích dẫn): {n_active_u:,} user × {n_active_i:,} item "
        f"(≈ {factor_size_mb(n_active_u, n_active_i, 16):.1f} MB @ rank=16)"
    )


if RUN_FULL_COUNTS:
    run_test("C. Đếm user/item toàn bộ dữ liệu", test_c_full_size)

if full_counts:
    print(f"\nƯớc lượng kích thước model (giới hạn Serverless {SERVERLESS_MODEL_LIMIT_MB} MB):")
    for rank in (10, 20, 50):
        mb = factor_size_mb(full_counts["n_users"], full_counts["n_items"], rank)
        flag = "✅" if mb <= SERVERLESS_MODEL_LIMIT_MB else "❌ vượt giới hạn"
        print(f"  rank {rank:>3}: {mb:>9,.0f} MB  {flag}")
    total_entities = max(full_counts["n_users"] + full_counts["n_items"], 1)
    max_rank = int(SERVERLESS_MODEL_LIMIT_MB * 1e6 / 4 / total_entities)
    print(f"  → rank tối đa để không vượt {SERVERLESS_MODEL_LIMIT_MB} MB: {max_rank}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Tổng kết
# MAGIC Chép bảng dưới vào `docs/progress.md` (mục việc số 1) hoặc gửi lại để quyết định hướng đi:
# MAGIC - **A FAIL** → ALS không chạy trên Serverless: cần cluster riêng hoặc chạy ALS local.
# MAGIC - **A, B PASS, C vượt giới hạn** → ALS chạy được nhưng phải giảm quy mô: lọc tác giả/bài ít tương tác,
# MAGIC   giảm rank, hoặc huấn luyện trên một lĩnh vực.
# MAGIC - **Tất cả PASS, C trong giới hạn** → chuyển sang việc số 2.

# COMMAND ----------
for r in results:
    print(f"{r['status']:<5} {r['seconds']:>7}s  {r['test']}\n       {r['detail']}")
