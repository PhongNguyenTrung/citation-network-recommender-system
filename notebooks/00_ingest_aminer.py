# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 📥 Notebook 00: Ingest AMiner DBLP (Raw JSON → Delta Tables)
# MAGIC **Big Data Course (CO3061 / CO3062) | HPC Lab – CSE – HCMUT**
# MAGIC
# MAGIC ## 🎯 Mục tiêu
# MAGIC Nạp **một lần duy nhất** file AMiner DBLP thô (~12GB JSON) thành các bảng Delta để các notebook sau đọc lại nhanh:
# MAGIC 1. **Bronze** `aminer_raw`: parse JSON theo schema tường minh (một lần đọc file thô).
# MAGIC 2. **Silver** `papers`: thuộc tính bài báo đã chuẩn hoá (venue lấy từ `venue.raw`).
# MAGIC 3. **Silver** `citations`: cạnh trích dẫn `src → dst` đã loại self-citation và cạnh trỏ tới bài không có trong tập.
# MAGIC
# MAGIC **Chuẩn bị**: upload file thô vào một Unity Catalog Volume, ví dụ `/Volumes/workspace/default/raw/dblp.v12.json`
# MAGIC (`CREATE VOLUME IF NOT EXISTS workspace.default.raw`), rồi sửa `RAW_PATH` bên dưới.
# MAGIC
# MAGIC Đây là bước đầu của pipeline: với `RESET_DERIVED = True` notebook xoá mọi bảng dẫn xuất và checkpoint
# MAGIC cũ trước khi nạp lại, để các notebook sau không đọc nhầm kết quả của lần chạy trước. File thô được giữ
# MAGIC nguyên. Thứ tự chạy đầy đủ: xem `docs/runbook_real_data.md`.

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1. Khởi tạo môi trường & cấu hình

# COMMAND ----------
import os
import sys
import time

possible_roots = [os.path.abspath(".."), os.path.abspath(".")]
for root in possible_roots:
    src_dir = os.path.join(root, "src")
    if os.path.exists(src_dir) and src_dir not in sys.path:
        sys.path.append(src_dir)
        repo_root = root
        break
else:
    repo_root = os.path.abspath("..")

if "spark" not in globals():
    from citation_network.config.spark import SparkSessionManager

    spark = SparkSessionManager().build()

if "display" not in globals():
    def display(df):
        return df.show(20, truncate=False) if hasattr(df, "show") else print(df)

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

# Schema đích (catalog.schema) và đường dẫn file thô – sửa theo workspace của bạn
TARGET_SCHEMA = "workspace.default" if ON_DATABRICKS else "default"
RAW_PATH = (
    f"/Volumes/{TARGET_SCHEMA.replace('.', '/')}/raw/dblp.v12.json"
    if ON_DATABRICKS
    else os.path.join(repo_root, "data", "sample", "tier1_papers.json")
)

# Xoá bảng dẫn xuất và checkpoint của lần chạy trước (file thô được giữ nguyên)
RESET_DERIVED = True
# Bảng do notebook 00 (bronze/silver), 03 (phân tích đồ thị) và 04 (ALS/Hybrid) ghi ra
DERIVED_TABLES = [
    "aminer_raw",
    "papers",
    "citations",
    "global_pagerank",
    "communities",
    "pagerank_anomalies",
    "train_pagerank",
    "als_train_interactions",
    "als_user_factors",
    "als_item_factors",
]
CHECKPOINT_ROOT = f"/Volumes/{TARGET_SCHEMA.replace('.', '/')}/checkpoints"

if ON_DATABRICKS:
    # Tạo sẵn Volume chứa file thô (không làm gì nếu đã tồn tại)
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {TARGET_SCHEMA}.raw")

print(f"✅ Spark Version: {spark.version}")
print(f"📂 Raw path: {RAW_PATH}")
print(f"🗄️ Target schema: {TARGET_SCHEMA}")

if not os.path.exists(RAW_PATH):
    raise FileNotFoundError(
        f"Không tìm thấy file thô: {RAW_PATH}\n"
        "→ Upload dblp.v12.json vào Volume: Catalog → workspace → default → raw → "
        "'Upload to this volume', hoặc sửa RAW_PATH trỏ tới vị trí file hiện có."
    )

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1b. Reset dữ liệu dẫn xuất

# COMMAND ----------
import shutil

if ON_DATABRICKS and RESET_DERIVED:
    for table in DERIVED_TABLES:
        spark.sql(f"DROP TABLE IF EXISTS {TARGET_SCHEMA}.{table}")
        print(f"🗑️ DROP TABLE {TARGET_SCHEMA}.{table}")
    if os.path.exists(CHECKPOINT_ROOT):
        for entry in os.listdir(CHECKPOINT_ROOT):
            shutil.rmtree(os.path.join(CHECKPOINT_ROOT, entry), ignore_errors=True)
        print(f"🗑️ Đã xoá checkpoint cũ trong {CHECKPOINT_ROOT}")
else:
    print("ℹ️ Bỏ qua reset (chạy local hoặc RESET_DERIVED = False)")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2. Bronze: Parse JSON thô một lần
# MAGIC `DataIngestionPipeline` tự nhận diện định dạng: file một-bản-ghi-mỗi-dòng (AMiner dump) được đọc dạng text
# MAGIC nên Spark chia được thành nhiều task; file JSON pretty-print nhiều dòng (dữ liệu mẫu) đọc bằng multiLine.

# COMMAND ----------
from citation_network.data.ingestion import DataIngestionPipeline

pipeline = DataIngestionPipeline(spark)
line_delimited = pipeline._is_line_delimited(RAW_PATH)
print(f"🔎 Định dạng phát hiện: {'một bản ghi mỗi dòng' if line_delimited else 'multiLine JSON'}")

t0 = time.time()
pipeline.load_raw_papers(RAW_PATH).write.mode("overwrite").saveAsTable(f"{TARGET_SCHEMA}.aminer_raw")
raw_df = spark.table(f"{TARGET_SCHEMA}.aminer_raw")
print(f"⏱️ Bronze: {raw_df.count():,} bản ghi trong {time.time() - t0:.1f}s")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3. Silver: Bảng `papers` và `citations`

# COMMAND ----------
t0 = time.time()
pipeline.extract_papers_df(raw_df).write.mode("overwrite").saveAsTable(f"{TARGET_SCHEMA}.papers")
papers_df = spark.table(f"{TARGET_SCHEMA}.papers")
n_papers = papers_df.count()
print(f"⏱️ papers: {n_papers:,} bài trong {time.time() - t0:.1f}s")

t0 = time.time()
raw_edges_df = pipeline.extract_citations_df(raw_df)
pipeline.clean_citations_df(raw_edges_df, papers_df).write.mode("overwrite").saveAsTable(
    f"{TARGET_SCHEMA}.citations"
)
citations_df = spark.table(f"{TARGET_SCHEMA}.citations")
n_edges = citations_df.count()
print(f"⏱️ citations: {n_edges:,} cạnh trong {time.time() - t0:.1f}s")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4. Kiểm tra chất lượng dữ liệu (Sanity Checks)

# COMMAND ----------
import pyspark.sql.functions as F

n_raw_edges = raw_edges_df.count()
print(f"🔗 Tỷ lệ cạnh giữ lại sau khi làm sạch: {n_edges / max(n_raw_edges, 1):.2%} ({n_edges:,}/{n_raw_edges:,})")

stats = papers_df.agg(
    F.min("year").alias("min_year"),
    F.max("year").alias("max_year"),
    F.sum(F.col("year").isNull().cast("int")).alias("missing_year"),
    F.avg((F.col("n_citation") == 0).cast("double")).alias("zero_citation_share"),
    F.avg((F.col("venue") == "Unknown").cast("double")).alias("unknown_venue_share"),
).collect()[0]
print(
    f"📅 Năm xuất bản: {stats['min_year']} – {stats['max_year']} | "
    f"thiếu năm: {stats['missing_year'] or 0:,} bài (gồm năm giả 1800, 1899 đã chuyển thành null)"
)
print(f"0️⃣ Tỷ lệ bài có n_citation = 0: {stats['zero_citation_share']:.2%}")
print(f"❓ Tỷ lệ bài không rõ venue: {stats['unknown_venue_share']:.2%}")

print("--- Top 10 venue theo số bài báo (venue phải là tên, không phải chuỗi JSON) ---")
display(papers_df.groupBy("venue").count().sort(F.col("count").desc()).limit(10))

# COMMAND ----------
# MAGIC %md
# MAGIC #### Năm bất thường (trước 1900)
# MAGIC Năm giả 1800 và 1899 đã được chuyển thành null. Các bài còn lại trước 1900 cần đọc qua: nếu tiêu đề cho thấy
# MAGIC năm không khớp (bài về máy tính, sách hiện đại) thì đó cũng là năm giả, cần bổ sung vào
# MAGIC `_PLACEHOLDER_YEARS` trong `src/citation_network/data/ingestion.py`.

# COMMAND ----------
early_papers = papers_df.filter(F.col("year") < 1900).orderBy("year")
print(f"🔎 {early_papers.count():,} bài có năm trước 1900:")
for r in early_papers.select("year", "n_citation", "venue", "title").collect():
    print(f"   {r.year} | {r.n_citation:>5} trích dẫn | {r.venue} | {(r.title or '')[:70]}")
