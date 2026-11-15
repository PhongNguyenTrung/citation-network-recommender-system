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

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ or "connect" in type(spark).__module__

# Dữ liệu thật: bảng Delta do notebook 00_ingest_aminer tạo ra (sửa schema nếu khác)
TARGET_SCHEMA = "workspace.default"
PAPERS_TABLE = f"{TARGET_SCHEMA}.papers"
CITATIONS_TABLE = f"{TARGET_SCHEMA}.citations"

if ON_DATABRICKS:
    missing_tables = [
        t for t in (PAPERS_TABLE, CITATIONS_TABLE) if not spark.catalog.tableExists(t)
    ]
    if missing_tables:
        raise RuntimeError(
            f"Chưa có bảng {missing_tables}: chạy notebook 00_ingest_aminer trước "
            "(xem docs/runbook_real_data.md)."
        )
    print(f"📂 Sử dụng bảng Delta: {PAPERS_TABLE}, {CITATIONS_TABLE}")
    papers_df = spark.table(PAPERS_TABLE)
    citations_df = spark.table(CITATIONS_TABLE)
else:
    # Chạy local: dataset Tier 1B (2,000 papers, ~10,870 edges)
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
# MAGIC #### Sanity check: Các bài báo kinh điển có PageRank cao không?
# MAGIC PageRank trên đồ thị trích dẫn ưu tiên bài cũ (điểm chảy ngược về các bài nền tảng), nên
# MAGIC bài mới như Attention (2017) khó lọt top toàn cục. Vì vậy bài được đánh giá theo **hạng trong
# MAGIC nhóm bài cùng năm xuất bản** (✅ nếu thuộc top 0,1% của năm); hạng và phân vị toàn cục chỉ để tham
# MAGIC khảo. Lưu ý: DBLP có nhiều bản ghi cho cùng một bài (arXiv, hội nghị, tạp chí), trích dẫn bị chia
# MAGIC giữa các bản.

# COMMAND ----------
CLASSIC_TITLES = [
    "attention is all you need",
    "deep residual learning for image recognition",
    "imagenet classification with deep convolutional neural networks",
    "imagenet: a large-scale hierarchical image database",
]
normalized_title = F.regexp_replace(F.lower(F.trim(F.col("title"))), r"\.$", "")
classics = papers_with_pr.filter(normalized_title.isin(CLASSIC_TITLES)).collect()
n_ranked = papers_with_pr.count()

if not classics:
    print("ℹ️ Không tìm thấy bài kinh điển nào trong dataset (bình thường với dữ liệu mẫu).")
for row in classics:
    higher = papers_with_pr.filter(F.col("global_pagerank") > row.global_pagerank)
    rank = higher.count() + 1
    year_size = papers_with_pr.filter(F.col("year") == row.year).count()
    year_rank = higher.filter(F.col("year") == row.year).count() + 1
    verdict = "✅" if year_size and year_rank / year_size <= 0.001 else "⚠️"
    print(
        f"{verdict} hạng {year_rank:,}/{year_size:,} năm {row.year} | hạng toàn cục {rank:,} "
        f"(top {rank / n_ranked:.3%}) | {row.title} ({row.venue}, {row.n_citation:,} trích dẫn)"
    )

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
# MAGIC Giả lập lịch sử đọc gồm 2 bài báo hạt giống: hai bài kinh điển ở trên có PageRank cao nhất (dữ
# MAGIC liệu mẫu thì lấy hai bài PageRank cao nhất). Phép đi ngẫu nhiên đi theo **cả hai chiều** trích dẫn
# MAGIC (`direction="both"`): bài nền tảng gần như không trích dẫn bài nào trong tập, nên nếu chỉ đi theo
# MAGIC tài liệu tham khảo thì không tới được đâu; đi ngược lại sẽ gặp các nghiên cứu tiếp nối.

# COMMAND ----------
seed_rows = sorted(classics, key=lambda r: -r.global_pagerank)[:2] or (
    papers_with_pr.sort(F.col("global_pagerank").desc()).limit(2).collect()
)
sample_seed_ids = [row.id for row in seed_rows]
for row in seed_rows:
    print(f"🎯 Seed: {row.title} ({row.venue}, {row.year})")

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

t0 = time.time()
communities_df = community_detector.run_lpa(max_iter=5)
# Trên Databricks: lưu nhãn cộng đồng để các bước sau không chạy lại LPA
if ON_DATABRICKS:
    communities_df.write.mode("overwrite").saveAsTable(f"{TARGET_SCHEMA}.communities")
    communities_df = spark.table(f"{TARGET_SCHEMA}.communities")
print(f"⏱️ LPA: {communities_df.count():,} đỉnh trong {time.time() - t0:.1f}s")

# Thống kê quy mô các cộng đồng nghiên cứu
comm_summary = communities_df.groupBy("community").agg(F.count("id").alias("paper_count"))
size_stats = comm_summary.agg(
    F.count("*").alias("n_comm"),
    F.sum((F.col("paper_count") == 1).cast("int")).alias("singletons"),
    F.sum((F.col("paper_count") >= 1000).cast("int")).alias("large"),
    F.sum(F.when(F.col("paper_count") >= 1000, F.col("paper_count")).otherwise(0)).alias(
        "papers_in_large"
    ),
).collect()[0]
print(
    f"🧩 {size_stats.n_comm:,} cộng đồng | {size_stats.singletons:,} chỉ có 1 bài | "
    f"{size_stats.large:,} cộng đồng ≥ 1000 bài chứa {size_stats.papers_in_large or 0:,} bài"
)

# Gắn nhãn chủ đề (fos đặc trưng nhất) cho các cộng đồng lớn để dễ đọc
MIN_COMMUNITY_SIZE = 1000 if ON_DATABRICKS else 20
large_communities = comm_summary.filter(F.col("paper_count") >= MIN_COMMUNITY_SIZE)
topic_labels = (
    CommunityDetector.community_topics(
        communities_df.join(large_communities, on="community", how="left_semi"), papers_df
    )
    .filter(F.col("topic_rank") <= 3)
    .groupBy("community")
    .agg(F.array_join(F.array_sort(F.collect_list("topic")), ", ").alias("topics"))
)

print("--- Top các cộng đồng tri thức lớn nhất phát hiện được ---")
display(
    large_communities.join(topic_labels, on="community", how="left")
    .sort(F.col("paper_count").desc())
    .limit(10)
)

# COMMAND ----------
# MAGIC %md
# MAGIC #### Khoảng trống nghiên cứu (Feature 2)
# MAGIC Hai cộng đồng là một khoảng trống khi **cùng chủ đề** (chung ít nhất 2 fos đặc trưng) nhưng trích
# MAGIC dẫn nhau **ít hơn kỳ vọng**: `bridge_ratio` = số cạnh thực tế / số cạnh kỳ vọng nếu nối ngẫu nhiên
# MAGIC theo bậc (configuration model). Hai lĩnh vực không liên quan ít trích dẫn nhau là bình thường.
# MAGIC - `topic_similarity`: độ giống chủ đề có trọng số IDF, nên chung chủ đề rộng ("Mathematics",
# MAGIC   "Algorithm") đóng góp rất ít so với chung chủ đề hẹp.
# MAGIC - Chỉ xét các cặp có kỳ vọng ≥ 10 cạnh: kỳ vọng nhỏ thì không có cạnh nào chưa phải bằng chứng.
# MAGIC - `gap_score` = `topic_similarity` × (1 − `bridge_ratio`): càng cao càng là khoảng trống rõ rệt.

# COMMAND ----------
t0 = time.time()
research_gaps_df = CommunityDetector.find_research_gaps(
    communities_df, citations_df, papers_df, min_community_size=MIN_COMMUNITY_SIZE
)
print(f"⏱️ Research gaps: {research_gaps_df.count():,} cặp cộng đồng liên quan trong {time.time() - t0:.1f}s")
# Tính top 10 một lần rồi dựng DataFrame nhỏ, tránh tính lại cả chuỗi crossJoin khi join thêm
top_gap_rows = research_gaps_df.limit(10).collect()
top_gaps = spark.createDataFrame(top_gap_rows, schema=research_gaps_df.schema)

# Hồ sơ hai cộng đồng: cùng năm, khác venue → khoảng trống liên ngành;
# lệch nhiều năm → hai thời kỳ của một lĩnh vực; cùng venue → LPA tách một lĩnh vực
gap_ids = [r.comm_a for r in top_gap_rows] + [r.comm_b for r in top_gap_rows]
profiles = CommunityDetector.community_profiles(
    communities_df.filter(F.col("community").isin(gap_ids)), papers_df
)


def profile_of(side: str):
    return profiles.select(
        F.col("community").alias(f"comm_{side}"),
        F.col("median_year").alias(f"year_{side}"),
        F.col("top_venues").alias(f"venues_{side}"),
    )


print("--- Top 10 Khoảng trống nghiên cứu (cùng chủ đề, ít trích dẫn qua lại nhất) ---")
display(
    top_gaps.join(profile_of("a"), on="comm_a", how="left")
    .join(profile_of("b"), on="comm_b", how="left")
    .select(
        "comm_a",
        "comm_b",
        "size_a",
        "size_b",
        "bridge_citations",
        "expected_bridges",
        "gap_score",
        "shared_topic_names",
        "year_a",
        "year_b",
        "venues_a",
        "venues_b",
    )
    .sort(F.col("gap_score").desc())
)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 6. Phát hiện Chu trình Gian lận Trích dẫn (Motif Finding & Cartel Audit)

# COMMAND ----------
motif_analyzer = MotifAnalyzer(
    graph=graph,
    edges_df=citations_df,
)

# 1. Chu trình trích dẫn 2 chiều (A ⟷ B), phân loại theo năm và tác giả
t0 = time.time()
reciprocal_df = motif_analyzer.find_reciprocal_cycles(papers_df=papers_df)
severity_counts = reciprocal_df.groupBy("audit_severity").count().collect()
print(f"⏱️ Reciprocal cycles: {sum(r['count'] for r in severity_counts):,} cặp trong {time.time() - t0:.1f}s")
for r in sorted(severity_counts, key=lambda r: -r["count"]):
    print(f"   {r.audit_severity:<18} {r['count']:,}")
print("   (LIKELY DATA ERROR: lệch > 1 năm | SELF-CITATION: chung tác giả | REVIEW: cần xem xét)")

# 2. Nhóm trích dẫn chéo: cặp tác giả lặp lại trên nhiều cặp REVIEW, trừ cặp từng đứng tên chung
cartels_df = MotifAnalyzer.find_citation_cartels(reciprocal_df, papers_df, min_pairs=2)
n_cartels = cartels_df.count()
if n_cartels > 0:
    print(f"🚨 {n_cartels:,} cặp tác giả trích dẫn chéo nhau qua ≥ 2 cặp bài báo")
    display(cartels_df.limit(10))
else:
    print("✅ Không có cặp tác giả nào trích dẫn chéo lặp lại.")

# COMMAND ----------
# MAGIC %md
# MAGIC #### PageRank so với số trích dẫn (so sánh trong nhóm bài cùng năm)
# MAGIC Mức kỳ vọng là **trung vị** PageRank trên mỗi trích dẫn của nhóm bài cùng năm, nên vài bài khổng lồ
# MAGIC (Shannon) không kéo lệch cả nhóm. Mỗi loại lấy 1% ở hai đầu của nhóm năm:
# MAGIC - 💎 **Hidden Gem**: top 1%, ≥ 3 trích dẫn, được các bài quan trọng trích dẫn (Chen et al., 2007).
# MAGIC   Ngưỡng 3 trích dẫn loại các bài chỉ "ăn theo" một bài khổng lồ có danh sách tham khảo bị cụt.
# MAGIC - 🚨 **Citation Inflation Suspect**: 1% thấp nhất, ≥ 10 trích dẫn, xuất bản từ năm 2000: trích dẫn
# MAGIC   chủ yếu đến từ các bài ít ảnh hưởng. Bài cũ hơn được loại vì chúng chủ yếu được các bài trẻ hơn
# MAGIC   hàng chục năm trích dẫn, PageRank thấp của các bài đó không nói lên việc thao túng.
# MAGIC
# MAGIC 🚨 một mình là bằng chứng yếu; bằng chứng mạnh nhất là bài vừa 🚨 vừa nằm trong cặp trích dẫn
# MAGIC qua lại `REVIEW`.

# COMMAND ----------
t0 = time.time()
anomalies_df = MotifAnalyzer.detect_pagerank_anomalies(
    papers_df=papers_df,
    pagerank_df=global_pr_df,
    anomaly_threshold=3.0,
    edges_df=citations_df,
)
if ON_DATABRICKS:
    anomalies_df.write.mode("overwrite").saveAsTable(f"{TARGET_SCHEMA}.pagerank_anomalies")
    anomalies_df = spark.table(f"{TARGET_SCHEMA}.pagerank_anomalies")
verdict_counts = anomalies_df.groupBy("verdict").count().collect()
print(f"⏱️ PageRank anomalies trong {time.time() - t0:.1f}s")
for r in verdict_counts:
    print(f"   {r.verdict}: {r['count']:,}")

anomaly_columns = ["id", "title", "venue", "year", "citations", "global_pagerank", "anomaly_ratio"]
print("--- Top 10 Hidden Gems ---")
display(
    anomalies_df.filter(F.col("verdict").startswith("💎"))
    .sort(F.col("anomaly_ratio").desc())
    .select(*anomaly_columns)
    .limit(10)
)
suspects_df = anomalies_df.filter(F.col("verdict").startswith("🚨"))
print("--- Top 10 Citation Inflation Suspects ---")
display(
    suspects_df.sort(F.col("anomaly_ratio").asc(), F.col("citations").desc())
    .select(*anomaly_columns)
    .limit(10)
)

# Bằng chứng kết hợp: 🚨 và nằm trong cặp trích dẫn qua lại REVIEW
review_papers = (
    reciprocal_df.filter(F.col("audit_severity") == "REVIEW")
    .select(F.col("paper_a").alias("id"))
    .union(
        reciprocal_df.filter(F.col("audit_severity") == "REVIEW").select(
            F.col("paper_b").alias("id")
        )
    )
    .distinct()
)
strong_suspects = suspects_df.join(review_papers, on="id", how="left_semi")
print(f"🚨🔁 {strong_suspects.count():,} bài vừa là Inflation Suspect vừa nằm trong cặp REVIEW")
display(
    strong_suspects.sort(F.col("anomaly_ratio").asc(), F.col("citations").desc())
    .select(*anomaly_columns)
    .limit(10)
)
