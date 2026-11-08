# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 📚 Citation Network Recommender System – Quickstart Demo
# MAGIC **HPC Lab – CSE – HCMUT | Big Data Course**
# MAGIC
# MAGIC Notebook này thực thi end-to-end pipeline kiểm thử trên nền tảng **Databricks Serverless Compute**:
# MAGIC 1. Khởi tạo & nạp dữ liệu mẫu AMiner DBLP
# MAGIC 2. Trích xuất thuộc tính bài báo (`papers_df`) & mạng lưới trích dẫn (`citations_df`)
# MAGIC 3. Chạy phân tích đồ thị: Phân phối trích dẫn & phân loại chu trình trích dẫn 2 chiều (Feature 4)
# MAGIC 4. Gợi ý tạp chí/hội nghị nộp bài (Feature 5)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1. Kiểm tra môi trường Spark & Repo Path

# COMMAND ----------
import os
import sys

# Đảm bảo root repo và src nằm trong Python path để import module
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

print(f"Spark Version: {spark.version}")
print(f"Python sys.path includes: {repo_root}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2. Nạp dữ liệu qua DataIngestionPipeline

# COMMAND ----------
from citation_network.data.ingestion import DataIngestionPipeline

# Đường dẫn tới dataset mẫu
sample_data_path = os.path.join(repo_root, "data", "sample", "sample_papers.json")
if not os.path.exists(sample_data_path):
    # Fallback đường dẫn tương đối trong Databricks Workspace
    sample_data_path = "data/sample/sample_papers.json"

ingestion = DataIngestionPipeline(spark)
papers_df, citations_df = ingestion.process(sample_data_path)

print(f"✅ Số lượng bài báo: {papers_df.count()}")
print(f"✅ Số lượng cạnh trích dẫn: {citations_df.count()}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3. Khám phá bảng dữ liệu Papers (`papers_df`)

# COMMAND ----------
display(papers_df.select("id", "title", "venue", "year", "n_citation"))

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4. Khám phá mạng lưới liên kết trích dẫn (`citations_df`)

# COMMAND ----------
display(citations_df)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5. Phân tích bậc trích dẫn (In-degree distribution)
# MAGIC Thống kê bài báo nào được trích dẫn nhiều nhất trong mạng lưới:

# COMMAND ----------
import pyspark.sql.functions as F

in_degree = (
    citations_df.groupBy("dst")
    .agg(F.count("src").alias("in_degree_citations"))
    .join(papers_df.select("id", "title", "venue", "year"), F.col("dst") == F.col("id"), "left")
    .select("id", "title", "venue", "year", "in_degree_citations")
    .orderBy(F.col("in_degree_citations").desc())
)

display(in_degree)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 6. Thử nghiệm Feature 4: Phân loại chu trình trích dẫn 2 chiều
# MAGIC Tìm các cặp bài báo trích dẫn qua lại lẫn nhau ($A \to B$ và $B \to A$). Trên dữ liệu thật phần lớn
# MAGIC các cặp này là hợp lệ, nên mỗi cặp được phân loại:
# MAGIC - `LIKELY DATA ERROR`: hai bài lệch nhau hơn 1 năm (bài cũ không thể trích bài mới hơn vài năm).
# MAGIC - `SELF-CITATION`: có chung tác giả (Part I/II, bản hội nghị và bản tạp chí).
# MAGIC - `REVIEW`: cùng thời điểm, khác tác giả, cần xem xét.

# COMMAND ----------
from citation_network.graph.motif import MotifAnalyzer

reciprocal_df = MotifAnalyzer(edges_df=citations_df).find_reciprocal_cycles(papers_df=papers_df)

print(f"🔁 Phát hiện {reciprocal_df.count()} chu trình trích dẫn 2 chiều:")
display(
    reciprocal_df.select(
        "paper_a", "paper_b", "year_a", "year_b", "shared_author", "audit_severity"
    )
)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 7. Thử nghiệm Feature 5: Venue Recommender
# MAGIC Giả lập tác giả muốn nộp bài mới và trích dẫn các paper `p_001` (Attention) và `p_004` (ImageNet):

# COMMAND ----------
from citation_network.features.venue_recommender import VenueRecommender
from citation_network.graph.pagerank import PageRankAnalyzer

# PageRank toàn cục làm thước đo uy tín venue
global_pr_df = PageRankAnalyzer(vertices_df=papers_df, edges_df=citations_df).run_global_pagerank(
    max_iter=10
)

venue_rec = VenueRecommender(papers_df, global_pr_df)
recommended_venues = venue_rec.recommend_by_references(
    reference_paper_ids=["p_001", "p_004"], top_k=5
)

print("🎯 Gợi ý Venue nộp bài phù hợp:")
display(recommended_venues)
