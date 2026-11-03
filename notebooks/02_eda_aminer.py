# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 📊 Notebook 02: Exploratory Data Analysis (EDA) on Academic Citation Networks
# MAGIC **Big Data Course (CO3061 / CO3062) | HPC Lab – CSE – HCMUT**
# MAGIC
# MAGIC ## 🎯 Mục tiêu phân tích (Objectives)
# MAGIC Khám phá toàn diện cấu trúc và đặc trưng của mạng lưới trích dẫn học thuật (**AMiner DBLP Citation Network**) bằng Apache Spark:
# MAGIC 1. **Degree Distribution (Phân phối bậc)**: Đo lường In-degree, Out-degree, kiểm chứng luật phân phối lũy thừa (**Power-law distribution**) và tính chất mạng không quy mô (**Scale-free network**).
# MAGIC 2. **Venue Impact Analysis**: Xếp hạng các hội nghị/tạp chí đầu ngành (CORE A*, Tier 1) theo sản lượng bài báo và chỉ số trích dẫn trung bình.
# MAGIC 3. **Temporal Dynamics & Citation Lag**: Phân tích xu hướng phát triển theo dòng thời gian và độ trễ trích dẫn $\Delta t = \text{year}_{\text{src}} - \text{year}_{\text{dst}}$.
# MAGIC 4. **Research Keywords & Fields of Study (FoS)**: Khám phá các chủ đề nghiên cứu nổi bật và ranh giới tri thức liên ngành.
# MAGIC 5. **Graph Sparsity & Big Data Implications**: Đo độ thưa thớt (sparsity) và chứng minh lý do bài toán bắt buộc phải kết hợp **GraphFrames PageRank + ALS Collaborative Filtering**.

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

# Khởi tạo hoặc tái sử dụng Spark Session
if "spark" not in globals():
    from citation_network.config.spark import SparkSessionManager

    spark = SparkSessionManager().build()

print(f"✅ Spark Version: {spark.version}")
print(f"✅ Repo Root: {repo_root}")

# Hỗ trợ hiển thị bảng biểu tương thích cả Databricks và Local Python
if "display" not in globals():
    def display(df):
        return df.show(20, truncate=False) if hasattr(df, "show") else print(df)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2. Nạp dữ liệu qua DataIngestionPipeline & Caching

# COMMAND ----------
import pyspark.sql.functions as F
from pyspark.sql.window import Window

from citation_network.data.ingestion import DataIngestionPipeline

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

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
    # Chạy local: dataset Tier 1B benchmark, hoặc dữ liệu mẫu
    data_candidates = [
        os.path.join(repo_root, "data", "sample", "tier1_papers.json"),
        "data/sample/tier1_papers.json",
        os.path.join(repo_root, "data", "sample", "sample_papers.json"),
        "data/sample/sample_papers.json",
    ]
    sample_path = next((p for p in data_candidates if os.path.exists(p)), data_candidates[-1])
    print(f"📂 Sử dụng dataset mẫu: {sample_path}")

    ingestion = DataIngestionPipeline(spark)
    papers_df, citations_df = ingestion.process(sample_path)

# Caching không cần thiết trên Databricks Serverless do compute tự động tối ưu hóa query plan

n_papers = papers_df.count()
n_edges = citations_df.count()

print(f"📊 Tổng số bài báo (Vertices |V|): {n_papers:,}")
print(f"🔗 Tổng số liên kết trích dẫn (Edges |E|): {n_edges:,}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3. Khám phá tổng quan lược đồ (Schema & Sample Data)

# COMMAND ----------
print("--- Lược đồ Papers DataFrame ---")
papers_df.printSchema()

print("\n--- Lược đồ Citations DataFrame ---")
citations_df.printSchema()

# Xem mẫu 5 bài báo đầu tiên
display(papers_df.select("id", "title", "venue", "year", "n_citation").limit(5))

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4. Phân tích bậc đồ thị (In-Degree & Out-Degree Distributions)
# MAGIC Trong mạng lưới trích dẫn có hướng:
# MAGIC - **In-Degree** (Bậc vào): Số lần bài báo được trích dẫn bởi các bài báo khác.
# MAGIC - **Out-Degree** (Bậc ra): Số tài liệu tham khảo (references) mà bài báo dẫn nguồn.

# COMMAND ----------
# 1. Tính In-Degree cho từng bài báo
in_degree_df = (
    citations_df.groupBy("dst")
    .agg(F.count("src").alias("in_degree"))
    .withColumnRenamed("dst", "id")
)

# 2. Tính Out-Degree cho từng bài báo
out_degree_df = (
    citations_df.groupBy("src")
    .agg(F.count("dst").alias("out_degree"))
    .withColumnRenamed("src", "id")
)

# 3. Kết hợp vào DataFrame tổng của các bài báo (bao gồm cả các đỉnh bậc 0)
degree_profile_df = (
    papers_df.select("id", "title", "venue", "year", "n_citation")
    .join(in_degree_df, on="id", how="left")
    .join(out_degree_df, on="id", how="left")
    .fillna({"in_degree": 0, "out_degree": 0})
)



print("--- Top bài báo có In-Degree cao nhất trong mạng ---")
display(
    degree_profile_df.select("id", "title", "venue", "year", "in_degree", "n_citation")
    .sort(F.col("in_degree").desc())
    .limit(10)
)

# COMMAND ----------
# MAGIC %md
# MAGIC #### Thống kê mô tả bậc trích dẫn (Degree Summary Statistics)

# COMMAND ----------
degree_stats = degree_profile_df.select(
    F.mean("in_degree").alias("mean_in_degree"),
    F.stddev("in_degree").alias("std_in_degree"),
    F.max("in_degree").alias("max_in_degree"),
    F.min("in_degree").alias("min_in_degree"),
    F.mean("out_degree").alias("mean_out_degree"),
    F.stddev("out_degree").alias("std_out_degree"),
    F.max("out_degree").alias("max_out_degree"),
    F.min("out_degree").alias("min_out_degree"),
)
display(degree_stats)

# COMMAND ----------
# MAGIC %md
# MAGIC #### `n_citation` (AMiner) so với In-Degree trong tập dữ liệu
# MAGIC `n_citation` là số trích dẫn AMiner ghi nhận trên toàn bộ nguồn của họ, còn In-Degree chỉ đếm các bài
# MAGIC **trong tập dữ liệu** trích dẫn bài đó, nên thường `n_citation` ≥ In-Degree; trường hợp ngược lại là
# MAGIC `n_citation` bị đếm thiếu. PageRank chạy trên đồ thị nên chỉ "thấy" In-Degree: các phân tích so sánh với
# MAGIC PageRank (Feature 4) dùng In-Degree để hai đại lượng đo trên cùng một tập trích dẫn.

# COMMAND ----------
citation_gap = degree_profile_df.withColumn(
    "decade", (F.floor(F.col("year") / 10) * 10).cast("int")
).withColumn("undercounted", (F.col("n_citation") < F.col("in_degree")).cast("int"))

undercount_stats = citation_gap.agg(
    F.sum("undercounted").alias("undercounted"),
    F.corr("n_citation", "in_degree").alias("pearson"),
).collect()[0]
print(
    f"📉 Bài có n_citation < In-Degree: {undercount_stats.undercounted:,} "
    f"({undercount_stats.undercounted / n_papers:.2%}) | Pearson(n_citation, In-Degree) = "
    f"{undercount_stats.pearson or 0.0:.3f}"
)

print("--- Tỷ lệ bài bị đếm thiếu theo thập kỷ xuất bản ---")
display(
    citation_gap.filter(F.col("decade").isNotNull())
    .groupBy("decade")
    .agg(
        F.count("*").alias("papers"),
        F.round(F.avg("undercounted") * 100, 2).alias("undercounted_pct"),
        F.round(F.avg("in_degree"), 2).alias("avg_in_degree"),
        F.round(F.avg("n_citation"), 2).alias("avg_n_citation"),
    )
    .sort("decade")
)

# COMMAND ----------
# MAGIC %md
# MAGIC #### Kiểm chứng phân phối lũy thừa (Power-Law / Heavy-Tailed Check)
# MAGIC Đếm tần suất các mức In-Degree để quan sát quy luật Pareto: số lượng bài báo giảm phi tuyến theo số trích dẫn.

# COMMAND ----------
in_degree_distribution = (
    degree_profile_df.groupBy("in_degree")
    .agg(F.count("id").alias("paper_count"))
    .sort("in_degree")
)
display(in_degree_distribution)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5. Phân tích Venues (Hội Nghị & Tạp Chí Đầu Ngành)
# MAGIC Khảo sát các Venue hàng đầu theo sản lượng công bố và tổng lượt trích dẫn.

# COMMAND ----------
venue_analysis = (
    papers_df.filter(F.col("venue").isNotNull() & (F.col("venue") != "Unknown"))
    .groupBy("venue")
    .agg(
        F.count("id").alias("total_papers"),
        F.sum("n_citation").alias("total_citations"),
        F.round(F.avg("n_citation"), 1).alias("avg_citations_per_paper"),
        F.max("n_citation").alias("max_citations"),
    )
    .sort(F.col("total_citations").desc())
)

print("--- Top 10 Venues có sức ảnh hưởng khoa học cao nhất ---")
display(venue_analysis.limit(10))

# COMMAND ----------
# MAGIC %md
# MAGIC ### 6. Phân tích Temporal Dynamics & Độ Trễ Trích Dẫn (Citation Lag)
# MAGIC Một bài báo xuất bản năm $Y_{\text{src}}$ trích dẫn bài báo xuất bản năm $Y_{\text{dst}}$.
# MAGIC Độ trễ trích dẫn được định nghĩa:
# MAGIC $$\Delta t = Y_{\text{src}} - Y_{\text{dst}}$$
# MAGIC Trong đồ thị DAG hợp lệ: $\Delta t \ge 0$.

# COMMAND ----------
# Chất lượng trường năm: thiếu năm, hoặc năm bất thường (V12 có bản ghi năm 1800)
year_quality = papers_df.agg(
    F.sum(F.col("year").isNull().cast("int")).alias("missing"),
    F.sum((F.col("year") < 1950).cast("int")).alias("before_1950"),
    F.min("year").alias("min_year"),
    F.max("year").alias("max_year"),
).collect()[0]
print(
    f"📅 Năm {year_quality.min_year} – {year_quality.max_year} | thiếu năm: {year_quality.missing or 0:,} "
    f"| trước 1950: {year_quality.before_1950 or 0:,}"
)

# Trích xuất năm xuất bản của src và dst
src_years = papers_df.select(F.col("id").alias("src"), F.col("year").alias("src_year"))
dst_years = papers_df.select(F.col("id").alias("dst"), F.col("year").alias("dst_year"))

citation_lags_df = (
    citations_df.join(src_years, on="src", how="inner")
    .join(dst_years, on="dst", how="inner")
    .withColumn("citation_lag", F.col("src_year") - F.col("dst_year"))
    .filter(F.col("citation_lag").isNotNull())
)

print("--- Thống kê độ trễ trích dẫn (Citation Lag) ---")
display(
    citation_lags_df.select(
        F.mean("citation_lag").alias("avg_citation_lag_years"),
        F.expr("percentile_approx(citation_lag, 0.5)").alias("median_citation_lag"),
        F.min("citation_lag").alias("min_citation_lag"),
        F.max("citation_lag").alias("max_citation_lag"),
        F.count(F.when(F.col("citation_lag") < 0, True)).alias("anomalous_negative_lags"),
    )
)

# Trích dẫn ngược thời gian: lệch 1 năm thường do preprint/bản xuất bản muộn; lệch nhiều năm là lỗi dữ liệu
print("--- Phân loại trích dẫn ngược thời gian (Δt < 0) ---")
display(
    citation_lags_df.filter(F.col("citation_lag") < 0)
    .withColumn(
        "category",
        F.when(F.col("citation_lag") == -1, "Δt = -1 (preprint / xuất bản muộn)").otherwise(
            "Δt ≤ -2 (lỗi liên kết dữ liệu)"
        ),
    )
    .groupBy("category")
    .count()
)

# Phân phối citation lag
lag_distribution = (
    citation_lags_df.groupBy("citation_lag")
    .agg(F.count("*").alias("count"))
    .sort("citation_lag")
)
display(lag_distribution)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 7. Phân tích Cụm Từ Khóa & Lĩnh Vực Nghiên Cứu (Keywords & FoS)

# COMMAND ----------
# Khảo sát các từ khóa nghiên cứu xuất hiện nhiều nhất
top_keywords = (
    papers_df.filter(F.col("keywords").isNotNull())
    .select(F.explode("keywords").alias("keyword"))
    .groupBy("keyword")
    .agg(F.count("*").alias("occurrences"))
    .sort(F.col("occurrences").desc())
)

print("--- Top 15 Từ khóa nghiên cứu phổ biến nhất ---")
display(top_keywords.limit(15))

# COMMAND ----------
# DBLP V12 không có trường `keywords`: chủ đề nằm trong `fos` (Field of Study, kèm trọng số w).
# Feature 2 (Research Gap) dùng `fos` để gắn nhãn chủ đề cho cộng đồng.
fos_coverage = papers_df.agg(
    F.avg((F.size(F.coalesce(F.col("fos"), F.array())) > 0).cast("double")).alias("share"),
    F.avg(F.size(F.coalesce(F.col("fos"), F.array()))).alias("avg_fos"),
).collect()[0]
print(
    f"🏷️ Bài có fos: {fos_coverage.share:.2%} | trung bình {fos_coverage.avg_fos:.1f} fos mỗi bài"
)

top_fos = (
    papers_df.select(F.explode("fos").alias("f"))
    .groupBy(F.col("f.name").alias("fos"))
    .agg(F.count("*").alias("papers"), F.round(F.avg("f.w"), 3).alias("avg_weight"))
    .sort(F.col("papers").desc())
)
print("--- Top 15 Lĩnh vực nghiên cứu (fos) phổ biến nhất ---")
display(top_fos.limit(15))

# COMMAND ----------
# MAGIC %md
# MAGIC ### 8. Phân tích Độ Thưa Thớt Đồ Thị (Graph Sparsity & Connectivity)
# MAGIC Trong mạng lưới học thuật, độ thưa thớt là nhân tố quyết định kiến trúc thuật toán:
# MAGIC $$\text{Graph Density} = \frac{|E|}{|V|(|V| - 1)}$$

# COMMAND ----------
max_possible_edges = n_papers * (n_papers - 1)
graph_density = (n_edges / max_possible_edges) if max_possible_edges > 0 else 0.0

# Đếm các bài báo cô lập (không trích ai và không được ai trích trong tập dữ liệu)
isolated_papers_count = (
    degree_profile_df.filter((F.col("in_degree") == 0) & (F.col("out_degree") == 0))
    .count()
)

isolated_ratio = (isolated_papers_count / n_papers) if n_papers > 0 else 0.0

print(f"🕸️ Số đỉnh (|V|): {n_papers:,}")
print(f"🕸️ Số cạnh thực tế (|E|): {n_edges:,}")
print(f"🕸️ Số cạnh tối đa có thể có: {max_possible_edges:,}")
print(f"📉 Mật độ đồ thị (Graph Density): {graph_density:.3e}")
print(f"🏝️ Số bài báo cô lập: {isolated_papers_count:,} ({isolated_ratio * 100:.2f}%)")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 9. Kết Luận & Bài Học Thiết Kế Hệ Thống (Key Engineering Takeaways)
# MAGIC
# MAGIC Từ kết quả phân tích khám phá dữ liệu (EDA), chúng ta rút ra các luận điểm nền tảng cho hệ thống Big Data:
# MAGIC 1. **Hiện tượng Head-Heavy (Quy luật 80/20)**:
# MAGIC    - Trên DBLP V12, 36,9% bài không được bài nào trong tập trích dẫn (In-Degree = 0), trong khi bài nhiều nhất (SIFT) có 22.892. In-Degree có đuôi dài (trung bình 9,3, độ lệch chuẩn 60,6), còn Out-Degree thì không (độ lệch chuẩn 11,8): số trích dẫn nhận được phân bố lũy thừa, số tài liệu tham khảo thì không.
# MAGIC    - ➡ *Giải pháp:* Cần **Personalized PageRank** để lan truyền trọng số uy tín tới các bài báo liên quan, thay vì chỉ lọc theo số trích dẫn đơn thuần.
# MAGIC 2. **Vấn đề Cold-Start do Độ Thưa Thớt Cực Cao**:
# MAGIC    - Mật độ đồ thị cực kỳ thấp (≈ $2 \cdot 10^{-6}$ trên DBLP V12: 45,5 triệu cạnh / 4,9 triệu đỉnh). Ma trận tương tác người dùng - bài báo sẽ bị thưa thớt nghiêm trọng.
# MAGIC    - ➡ *Giải pháp:* Cần mô hình **MLlib ALS Implicit Matrix Factorization** để học biểu diễn tiềm ẩn (latent vectors), bù đắp cho các cạnh đồ thị bị thiếu.
# MAGIC 3. **Độ trễ thời gian (Citation Lag) & Age Bias**:
# MAGIC    - Độ trễ trích dẫn phổ biến nhất là 2 năm, trung vị 5 năm, trung bình 7,1 năm. Các bài báo xuất sắc mới xuất bản (1–2 năm) sẽ chịu thiệt thòi lớn.
# MAGIC    - Trích dẫn luôn chảy từ bài mới về bài cũ, nên PageRank ưu tiên bài cũ: mọi so sánh uy tín cần **chuẩn hoá theo năm xuất bản**.
# MAGIC    - ➡ *Giải pháp:* Phát triển **Feature 3 (Rising Star Predictor)** kết hợp Authority Score và Citation Velocity để phát hiện sớm các ấn phẩm tiềm năng.
# MAGIC 4. **Chất lượng dữ liệu: trích dẫn ngược thời gian ($\Delta t < 0$), năm bất thường, `n_citation` khác In-Degree**:
# MAGIC    - 0,84% số cạnh có $\Delta t < 0$. Hai phần ba trong số đó là $\Delta t = -1$, chủ yếu do preprint hoặc bản xuất bản muộn; $\Delta t \le -2$ là lỗi liên kết tham chiếu hoặc nhiều phiên bản của cùng một bài bị gộp. Đây là **lỗi dữ liệu, không phải gian lận**.
# MAGIC    - `n_citation` trung bình gấp khoảng 2 lần In-Degree ở mọi thập kỷ, vì AMiner đếm cả trích dẫn từ ngoài tập. Chỉ 0,78% bài có `n_citation` < In-Degree, chủ yếu là bài thập niên 2010–2020. Các phân tích so với PageRank dùng In-Degree để đo trên cùng một đồ thị.
# MAGIC    - ➡ *Giải pháp:* **Feature 4 (Predatory Ring Audit)** phân loại các chu trình $A \leftrightarrow B$ thành lỗi dữ liệu / tự trích dẫn / cần xem xét, và chỉ tìm nhóm trích dẫn chéo trong nhóm cần xem xét.
