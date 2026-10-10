# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 📚 Citation Network Recommender System – Quickstart Demo
# MAGIC **HPC Lab – CSE – HCMUT | Big Data Course**
# MAGIC
# MAGIC Notebook này thực thi end-to-end pipeline kiểm thử trên nền tảng **Databricks Serverless Compute**:
# MAGIC 1. Khởi tạo & nạp dữ liệu mẫu AMiner DBLP
# MAGIC 2. Trích xuất thuộc tính bài báo (`papers_df`) & mạng lưới trích dẫn (`citations_df`)
# MAGIC 3. Chạy phân tích đồ thị: Phân phối trích dẫn & kiểm tra chu trình gian lận trích dẫn (Feature 4)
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

print(f"Spark Version: {spark.version}")
print(f"Python sys.path includes: {repo_root}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2. Nạp dữ liệu qua DataIngestionPipeline

# COMMAND ----------
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.data.schemas import get_paper_schema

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
# MAGIC ### 6. Thử nghiệm Feature 4: Phát hiện chu trình trích dẫn gian lận (Citation Ring)
# MAGIC Tìm các cặp bài báo trích dẫn qua lại lẫn nhau: $A \to B$ và $B \to A$

# COMMAND ----------
mutual_citations = (
    citations_df.alias("c1")
    .join(
        citations_df.alias("c2"),
        (F.col("c1.src") == F.col("c2.dst")) & (F.col("c1.dst") == F.col("c2.src")),
    )
    .filter(F.col("c1.src") < F.col("c1.dst"))
    .select(
        F.col("c1.src").alias("paper_A"),
        F.col("c1.dst").alias("paper_B"),
    )
)

print(f"⚠️ Phát hiện {mutual_citations.count()} chu trình trích dẫn chéo khả nghi:")
display(mutual_citations)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 7. Thử nghiệm Feature 5: Venue Recommender
# MAGIC Giả lập tác giả muốn nộp bài mới và trích dẫn các paper `p_001` (Attention) và `p_004` (ImageNet):

# COMMAND ----------
from citation_network.features.venue_recommender import VenueRecommender

# Giả lập bảng PageRank cơ bản để tính uy tín
mock_pagerank = papers_df.select(
    F.col("id"), (F.col("n_citation") / 10000.0).alias("global_pagerank")
)

venue_rec = VenueRecommender(papers_df, mock_pagerank)
recommended_venues = venue_rec.recommend_by_references(
    reference_paper_ids=["p_001", "p_004"], top_k=5
)

print("🎯 Gợi ý Venue nộp bài phù hợp:")
display(recommended_venues)
