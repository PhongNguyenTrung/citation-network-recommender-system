# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 🕸️ Notebook 03: Graph Analytics Core – PageRank, Communities & Fraud Detection
# MAGIC **Big Data Course (CO3061 / CO3062) | HPC Lab – CSE – HCMUT**
# MAGIC
# MAGIC ## 🎯 Mục tiêu phân tích đồ thị (Graph Analytics Objectives)
# MAGIC Khai thác cấu trúc mạng lưới học thuật trên nền tảng **GraphFrames & PySpark Core (Track A)**:
# MAGIC 1. **Global PageRank**: Tính toán điểm uy tín học thuật toàn cục dựa trên dòng chảy ngẫu nhiên (random walk).
# MAGIC 2. **Spearman Rank Correlation**: Đo lường tương quan giữa uy tín PageRank và lượt trích dẫn thực tế ($r_s$).
# MAGIC 3. **Multi-Seed Personalized PageRank (PPR)**: Lan truyền xác suất từ lịch sử đọc bài báo của nhà nghiên cứu ($S = [s_1, s_2, \dots]$) để gợi ý bài báo lân cận.
# MAGIC 4. **Label Propagation Algorithm (LPA)**: Phân cụm đồ thị thành các cộng đồng học thuật và tính mật độ cầu nối liên ngành (**Feature 2**).
# MAGIC 5. **Motif Finding & Citation Cartel Audit**: Truy quét các chu trình trích dẫn 2 chiều ($A \leftrightarrow B$) và phát hiện gian lận thổi phồng PageRank (**Feature 4**).

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1. Khởi tạo môi trường & PySpark Session

# COMMAND ----------
import os
import sys

# Tự động nhận diện thư mục root của dự án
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

print(f"✅ Spark Version: {spark.version}")
print(f"✅ Repo Root: {repo_root}")

if "display" not in globals():
    def display(df):
        return df.show(20, truncate=False) if hasattr(df, "show") else print(df)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2. Nạp dữ liệu Tier 1B Benchmark & Xây dựng Đồ thị

# COMMAND ----------
import pyspark.sql.functions as F

from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.graph.builder import CitationGraphBuilder
from citation_network.graph.community import CommunityDetector
from citation_network.graph.motif import MotifAnalyzer
from citation_network.graph.pagerank import PageRankAnalyzer, compute_spearman_correlation

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

# Dữ liệu thật: bảng Delta do notebook 00_ingest_aminer tạo ra (sửa schema nếu khác)
TARGET_SCHEMA = "workspace.default"
PAPERS_TABLE = f"{TARGET_SCHEMA}.papers"
CITATIONS_TABLE = f"{TARGET_SCHEMA}.citations"

if (
    ON_DATABRICKS
    and spark.catalog.tableExists(PAPERS_TABLE)
    and spark.catalog.tableExists(CITATIONS_TABLE)
):
    print(f"📂 Sử dụng bảng Delta: {PAPERS_TABLE}, {CITATIONS_TABLE}")
    papers_df = spark.table(PAPERS_TABLE)
    citations_df = spark.table(CITATIONS_TABLE)
else:
    # Fallback: dataset Tier 1B (2,000 papers, ~10,870 edges)
    data_candidates = [
        os.path.join(repo_root, "data", "sample", "tier1_papers.json"),
        "data/sample/tier1_papers.json",
        os.path.join(repo_root, "data", "sample", "sample_papers.json"),
        "data/sample/sample_papers.json",
    ]
    dataset_path = next((p for p in data_candidates if os.path.exists(p)), data_candidates[-1])
    print(f"📂 Sử dụng dataset mẫu: {dataset_path}")

    pipeline = DataIngestionPipeline(spark)
    papers_df, citations_df = pipeline.process(dataset_path, clean_edges=True)

print(f"📊 Vertices (Papers): {papers_df.count():,}")
print(f"🔗 Edges (Clean Citations): {citations_df.count():,}")

# Khởi tạo Graph Builder
graph_builder = CitationGraphBuilder(papers_df, citations_df)
has_graphframes = graph_builder.is_graphframes_available()
print(f"⚡ GraphFrames Library Available: {has_graphframes}")

try:
    graph = graph_builder.build_graphframe() if has_graphframes else None
except Exception as e:
    print(f"ℹ️ Sử dụng native PySpark distributed graph engine ({e})")
    graph = None

# Thư mục checkpoint để ngắt lineage của vòng lặp PageRank/LPA (native engine).
# Bắt buộc với dữ liệu thật trên Serverless (không có cache()/setCheckpointDir).
# Trên Databricks, Volume `checkpoints` được tạo tự động nếu chưa có.
if ON_DATABRICKS:
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {TARGET_SCHEMA}.checkpoints")
CHECKPOINT_DIR = (
    f"/Volumes/{TARGET_SCHEMA.replace('.', '/')}/checkpoints/graph" if ON_DATABRICKS else None
)
print(f"💾 Checkpoint dir: {CHECKPOINT_DIR}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3. Global PageRank: Đo lường Uy tín Học thuật Toàn cục

# COMMAND ----------
pr_analyzer = PageRankAnalyzer(
    graph=graph,
    vertices_df=papers_df,
    edges_df=citations_df,
    reset_prob=0.15,
    checkpoint_dir=CHECKPOINT_DIR,
)

import time

t0 = time.time()
global_pr_df = pr_analyzer.run_global_pagerank(max_iter=15)

# Trên Databricks: lưu điểm PageRank thành bảng để các tính năng 3/4/5 dùng lại, không tính lại
if ON_DATABRICKS:
    global_pr_df.write.mode("overwrite").saveAsTable(f"{TARGET_SCHEMA}.global_pagerank")
    global_pr_df = spark.table(f"{TARGET_SCHEMA}.global_pagerank")
print(f"⏱️ Global PageRank: {global_pr_df.count():,} đỉnh trong {time.time() - t0:.1f}s")

# Kết hợp với metadata của bài báo
papers_with_pr = papers_df.select("id", "title", "venue", "year", "n_citation").join(
    global_pr_df, on="id", how="inner"
)

print("--- Top 10 Bài báo có PageRank cao nhất mạng lưới ---")
display(papers_with_pr.sort(F.col("global_pagerank").desc()).limit(10))

# COMMAND ----------
# MAGIC %md
# MAGIC #### Sanity check: Các bài báo kinh điển có nằm trong Top-50 PageRank?

# COMMAND ----------
CLASSIC_TITLES = [
    "attention is all you need",
    "deep residual learning for image recognition",
    "imagenet classification with deep convolutional neural networks",
    "imagenet: a large-scale hierarchical image database",
]
normalized_title = F.regexp_replace(F.lower(F.trim(F.col("title"))), r"\.$", "")
classics = papers_with_pr.filter(normalized_title.isin(CLASSIC_TITLES)).collect()

if not classics:
    print("ℹ️ Không tìm thấy bài kinh điển nào trong dataset (bình thường với dữ liệu mẫu).")
for row in classics:
    rank = papers_with_pr.filter(F.col("global_pagerank") > row.global_pagerank).count() + 1
    verdict = "✅ Top-50" if rank <= 50 else "⚠️ Ngoài Top-50"
    print(f"{verdict} | hạng {rank:,} | {row.title} ({row.venue}, {row.year}, {row.n_citation:,} trích dẫn)")

# COMMAND ----------
# MAGIC %md
# MAGIC #### Kiểm định tương quan Spearman ($r_s$) giữa PageRank và Citation Count

# COMMAND ----------
spearman_r = compute_spearman_correlation(papers_with_pr, "global_pagerank", "n_citation")
print(f"📈 Hệ số tương quan hạng Spearman (PageRank ⟷ Citations): {spearman_r:.4f}")
if spearman_r > 0.6:
    print("✅ Mạng lưới có tính nhất quán cao: Uy tín ngẫu nhiên tương quan mạnh với số trích dẫn.")
else:
    print(
        "ℹ️ PageRank phát hiện các bài báo có vị trí chiến lược trên đồ thị vượt trội so với số trích dẫn thô."
    )

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4. Multi-Seed Personalized PageRank (PPR) cho Nhà Nghiên Cứu
# MAGIC Giả lập lịch sử đọc gồm 2 bài báo hạt giống:

# COMMAND ----------
sample_seed_ids = [
    row.id for row in papers_with_pr.sort(F.col("global_pagerank").desc()).limit(2).collect()
]
print(f"🎯 Seed papers lịch sử đọc: {sample_seed_ids}")

ppr_df = pr_analyzer.run_personalized_pagerank(
    seed_paper_ids=sample_seed_ids,
    max_iter=12,
    weights=[0.6, 0.4],
)

personalized_recommendations = (
    papers_df.select("id", "title", "venue", "year", "n_citation")
    .join(ppr_df, on="id", how="inner")
    .filter(~F.col("id").isin(sample_seed_ids))  # Loại trừ các bài đã đọc
    .sort(F.col("ppr_score").desc())
)

print("--- Top 10 Bài báo được gợi ý qua Personalized PageRank ---")
display(personalized_recommendations.limit(10))

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5. Phát hiện Cộng đồng Tri thức (Label Propagation Algorithm - LPA)

# COMMAND ----------
community_detector = CommunityDetector(
    graph=graph,
    vertices_df=papers_df,
    edges_df=citations_df,
    checkpoint_dir=CHECKPOINT_DIR,
)

communities_df = community_detector.run_lpa(max_iter=5)

# Thống kê quy mô các cộng đồng nghiên cứu
comm_summary = (
    communities_df.groupBy("community")
    .agg(F.count("id").alias("paper_count"))
    .sort(F.col("paper_count").desc())
)

print("--- Top các cộng đồng tri thức lớn nhất phát hiện được ---")
display(comm_summary.limit(10))

# Phân tích mật độ cầu nối liên ngành (Feature 2 - Research Gap)
bridge_density_df = CommunityDetector.compute_bridge_density(communities_df, citations_df)
print("--- Top 10 Khoảng trống nghiên cứu (Mật độ cầu nối thấp nhất) ---")
display(bridge_density_df.limit(10))

# COMMAND ----------
# MAGIC %md
# MAGIC ### 6. Phát hiện Chu trình Gian lận Trích dẫn (Motif Finding & Cartel Audit)

# COMMAND ----------
motif_analyzer = MotifAnalyzer(
    graph=graph,
    edges_df=citations_df,
)

# 1. Phát hiện chu trình trích dẫn tương hỗ 2 chiều (A ⟷ B)
reciprocal_cartels = motif_analyzer.find_reciprocal_cycles()
n_cartels = reciprocal_cartels.count()

if n_cartels > 0:
    print(f"🚨 CẢNH BÁO: Phát hiện {n_cartels} chu trình trích dẫn 2 chiều (A ⟷ B)!")
    display(reciprocal_cartels.limit(10))
else:
    print("✅ Không phát hiện chu trình trích dẫn đối ứng 2 chiều bất thường.")

# 2. Phát hiện các bài báo có tỷ lệ bất thường PageRank (Anomaly Ratio)
anomalies_df = MotifAnalyzer.detect_pagerank_anomalies(
    papers_df=papers_df,
    pagerank_df=global_pr_df,
    anomaly_threshold=3.0,
)

print("--- Bảng kiểm tra Anomaly Ratio của các bài báo ---")
display(
    anomalies_df.select(
        "id", "title", "venue", "n_citation", "global_pagerank", "anomaly_ratio", "verdict"
    ).limit(10)
)
