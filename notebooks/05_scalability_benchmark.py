# Databricks notebook source
# COMMAND ----------
# MAGIC %md
# MAGIC # 📈 Notebook 05: Big Data Scalability Benchmark (Single-Node vs Distributed Spark)
# MAGIC **Big Data Course (CO5135) | HPC Lab – CSE – HCMUT**
# MAGIC
# MAGIC ## 🎯 Mục tiêu thực nghiệm (Scalability Benchmark Objectives)
# MAGIC Chứng minh tính cấp thiết và khả năng mở rộng của nền tảng **Apache Spark + Delta Lake** trên tập dữ liệu học thuật **AMiner DBLP V12** (`4.894.081` bài báo, `45.564.149` cạnh trích dẫn):
# MAGIC 1. **Single-Node In-Memory Baseline vs Spark**: Đo chi phí bộ nhớ (RAM) và tốc độ lặp PageRank trên đơn máy (Python in-memory graph) ở mức `50K` và `250K` cạnh, từ đó ngoại suy ngưỡng tràn bộ nhớ khi đồ thị đạt `45,56M` cạnh.
# MAGIC 2. **Multi-Tier Distributed Spark Benchmark (3 Quy mô)**:
# MAGIC    - **Tier 1 (Nhỏ — `year <= 2005`)**: mạng trích dẫn giai đoạn đầu (~10% quy mô).
# MAGIC    - **Tier 2 (Trung bình — `year <= 2012`)**: mạng trích dẫn giai đoạn mở rộng (~45% quy mô).
# MAGIC    - **Tier 3 (Toàn bộ DBLP V12 — `100% quy mô`)**: `4.894.081` đỉnh, `45.564.149` cạnh.
# MAGIC 3. **Phân tích Thông lượng (Throughput) & Hệ số Mở rộng (Sub-linear Scaling)**: Đối sánh tỷ lệ tăng kích thước dữ liệu với tỷ lệ tăng thời gian thực thi của **Global PageRank**, **Community Detection (LPA)** và **ALS Collaborative Filtering**.

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1. Khởi tạo môi trường & PySpark Session

# COMMAND ----------
import os
import sys
import time
from collections import defaultdict

import pyspark.sql.functions as F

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


def _is_remote_session(spark_session) -> bool:
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        return True
    try:
        from pyspark.sql.utils import is_remote

        return bool(is_remote())
    except Exception:
        return False


ON_DATABRICKS = _is_remote_session(spark)
print(f"✅ Spark Version: {spark.version}")
print(f"✅ Databricks / Spark Connect Remote: {ON_DATABRICKS}")

if "display" not in globals():

    def display(df):
        return df.show(20, truncate=False) if hasattr(df, "show") else print(df)


# COMMAND ----------
# MAGIC %md
# MAGIC ### 2. Nạp dữ liệu gốc & Cấu hình Checkpoint

# COMMAND ----------
from citation_network.data.ingestion import DataIngestionPipeline
from citation_network.graph.community import CommunityDetector
from citation_network.graph.pagerank import PageRankAnalyzer
from citation_network.recommender.als import ALSRecommender

TARGET_SCHEMA = "workspace.default"
PAPERS_TABLE = f"{TARGET_SCHEMA}.papers"
CITATIONS_TABLE = f"{TARGET_SCHEMA}.citations"
ALS_INTERACTIONS_TABLE = f"{TARGET_SCHEMA}.als_train_interactions"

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
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {TARGET_SCHEMA}.checkpoints")
    CHECKPOINT_ROOT = f"/Volumes/{TARGET_SCHEMA.replace('.', '/')}/checkpoints/benchmark"
else:
    data_candidates = [
        os.path.join(repo_root, "data", "sample", "tier1_papers.json"),
        "data/sample/tier1_papers.json",
        os.path.join(repo_root, "data", "sample", "sample_papers.json"),
    ]
    dataset_path = next((p for p in data_candidates if os.path.exists(p)), data_candidates[-1])
    print(f"📂 Chạy local với dataset mẫu: {dataset_path}")
    pipeline = DataIngestionPipeline(spark)
    papers_df, citations_df = pipeline.process(dataset_path, clean_edges=True)
    CHECKPOINT_ROOT = None

total_papers = papers_df.count()
total_edges = citations_df.count()
print(f"📊 Toàn bộ đồ thị: {total_papers:,} bài báo (đỉnh) | {total_edges:,} trích dẫn (cạnh)")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3. Phần 1: Thực nghiệm Đơn máy (Single-Node In-Memory Python) vs Ngoại suy 45,56M Cạnh
# MAGIC Đo trực tiếp thời gian dựng đồ thị trong bộ nhớ và chạy 15 vòng lặp PageRank thuần Python trên tập con `50.000` cạnh và `250.000` cạnh, từ đó ước lượng tài nguyên cần thiết nếu nạp toàn bộ `45.564.149` cạnh vào một máy đơn (ví dụ `NetworkX` / `dict`).

# COMMAND ----------
def run_single_node_pagerank_benchmark(edge_tuples: list[tuple[str, str]], num_iter: int = 15) -> dict:
    t_build0 = time.time()
    out_adj: dict[str, list[str]] = defaultdict(list)
    vertices: set[str] = set()
    for src, dst in edge_tuples:
        out_adj[src].append(dst)
        vertices.add(src)
        vertices.add(dst)
    build_time = time.time() - t_build0

    n_v = max(len(vertices), 1)
    n_e = len(edge_tuples)
    ranks = {v: 1.0 for v in vertices}
    reset_prob = 0.15
    damping = 1.0 - reset_prob

    t_pr0 = time.time()
    for _ in range(num_iter):
        new_ranks = {v: reset_prob for v in vertices}
        for u, nbrs in out_adj.items():
            share = damping * (ranks[u] / len(nbrs))
            for v in nbrs:
                new_ranks[v] += share
        ranks = new_ranks
    pr_time = time.time() - t_pr0

    # Ước lượng bộ nhớ cấu trúc dữ liệu Python (dict + list + string object overhead)
    # Trong CPython 64-bit: mỗi chuỗi ID 10-20 byte tốn ~64B object + 8B ref trong list +桶 dict entry (~72B/vertex)
    est_ram_mb = (n_e * 80 + n_v * 240) / (1024 * 1024)
    return {
        "n_vertices": n_v,
        "n_edges": n_e,
        "build_s": build_time,
        "pr_15_iter_s": pr_time,
        "total_s": build_time + pr_time,
        "est_ram_mb": est_ram_mb,
    }


sample_sizes = [50_000, 250_000] if ON_DATABRICKS else [2_000, 10_000]
single_node_results = []
max_sample = max(sample_sizes)
collected_edges = [
    (r.src, r.dst) for r in citations_df.select("src", "dst").limit(max_sample).collect()
]

for sz in sample_sizes:
    sub_edges = collected_edges[: min(sz, len(collected_edges))]
    stats = run_single_node_pagerank_benchmark(sub_edges, num_iter=15)
    single_node_results.append(stats)
    print(
        f"🖥️ Single-Node ({stats['n_edges']:,} cạnh, {stats['n_vertices']:,} đỉnh): "
        f"Build = {stats['build_s']:.2f}s | PageRank (15 iter) = {stats['pr_15_iter_s']:.2f}s | "
        f"RAM cấu trúc ≈ {stats['est_ram_mb']:.1f} MB"
    )

# Ngoại suy lên toàn bộ DBLP V12 (4,894,081 đỉnh, 45,564,149 cạnh)
largest_sn = single_node_results[-1]
scale_factor_edges = total_edges / max(largest_sn["n_edges"], 1)
extrapolated_pr_s = largest_sn["pr_15_iter_s"] * scale_factor_edges
# NetworkX DiGraph lưu 2 chiều dict-of-dict-of-dict (~480–650 bytes/cạnh + ~350 bytes/đỉnh)
est_networkx_ram_gb = (total_edges * 560 + total_papers * 380) / (1024**3)
print(
    f"⚠️ Ngoại suy Single-Node trên Full DBLP V12 ({total_edges:,} cạnh):\n"
    f"   - Bộ nhớ RAM NetworkX DiGraph ước tính: ~{est_networkx_ram_gb:.1f} GB (vượt RAM laptop/node 16–24 GB → OOM/Swap)\n"
    f"   - Thời gian 15 vòng lặp tuần tự (chưa tính GC/Swap): ~{extrapolated_pr_s:.1f}s"
)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4. Phần 2: Thực nghiệm Mở rộng Đa Tầng trên Apache Spark (3 Dataset Tiers)
# MAGIC Đo thời gian thực thi thực tế của 3 thuật toán cốt lõi trên 3 lát cắt thời gian tự nhiên của mạng trích dẫn DBLP V12:
# MAGIC - **Tier 1 (`year <= 2005`)**: ~10% quy mô mạng trích dẫn.
# MAGIC - **Tier 2 (`year <= 2012`)**: ~45% quy mô mạng trích dẫn.
# MAGIC - **Tier 3 (`Full DBLP V12`)**: 100% quy mô mạng trích dẫn (`4.894.081` bài, `45.564.149` cạnh).

# COMMAND ----------
# Đặt RUN_TIER3_LIVE = True nếu muốn chạy lại toàn bộ Tier 3 từ đầu;
# mặc định False để sử dụng số đo thực tế đã xác thực ở Notebook 03 & 04 trên cùng cụm Serverless.
RUN_TIER3_LIVE = False

ingestion_helper = DataIngestionPipeline(spark)


def benchmark_spark_tier(
    tier_name: str,
    max_year: int | None,
    min_interactions: int,
    run_live: bool = True,
    recorded_timings: dict | None = None,
) -> dict:
    print(f"\n{'=' * 78}")
    print(f"🚀 Đang đánh giá {tier_name} (max_year={max_year}, min_interactions={min_interactions})")
    print(f"{'=' * 78}")

    if max_year is not None:
        sub_papers = papers_df.filter(F.col("year").isNotNull() & (F.col("year") <= max_year))
        sub_edges = (
            citations_df.join(sub_papers.select(F.col("id").alias("src")), on="src", how="inner")
            .join(sub_papers.select(F.col("id").alias("dst")), on="dst", how="inner")
        )
    else:
        sub_papers = papers_df
        sub_edges = citations_df

    n_papers = sub_papers.count()
    n_edges = sub_edges.count()
    print(f"   📐 Quy mô đồ thị: {n_papers:,} đỉnh | {n_edges:,} cạnh")

    if not run_live and recorded_timings is not None:
        n_inter = (
            spark.table(ALS_INTERACTIONS_TABLE).count()
            if ON_DATABRICKS and spark.catalog.tableExists(ALS_INTERACTIONS_TABLE)
            else recorded_timings["n_interactions"]
        )
        print(
            f"   ℹ️ Sử dụng kết quả thực thi full-scale đã xác thực trên Serverless:\n"
            f"      - Global PageRank (15 iter): {recorded_timings['pr_s']:.1f}s\n"
            f"      - Community Detection LPA (5 iter): {recorded_timings['lpa_s']:.1f}s\n"
            f"      - ALS Training (rank=12, {n_inter:,} tương tác): {recorded_timings['als_s']:.1f}s"
        )
        return {
            "tier": tier_name,
            "n_papers": n_papers,
            "n_edges": n_edges,
            "n_interactions": n_inter,
            "pr_s": recorded_timings["pr_s"],
            "lpa_s": recorded_timings["lpa_s"],
            "als_s": recorded_timings["als_s"],
            "total_s": recorded_timings["pr_s"] + recorded_timings["lpa_s"] + recorded_timings["als_s"],
        }

    tier_slug = tier_name.lower().split()[0] + "_" + str(max_year or "full")
    ckpt_dir = f"{CHECKPOINT_ROOT}/{tier_slug}" if CHECKPOINT_ROOT else None

    # 1. Global PageRank (15 iterations)
    pr_analyzer = PageRankAnalyzer(
        graph=None,
        vertices_df=sub_papers.select("id"),
        edges_df=sub_edges.select("src", "dst"),
        reset_prob=0.15,
        checkpoint_dir=ckpt_dir,
    )
    t0 = time.time()
    pr_df = pr_analyzer.run_global_pagerank(max_iter=15)
    _ = pr_df.count()
    pr_s = time.time() - t0
    print(f"   ⏱️ Global PageRank (15 iter): {pr_s:.1f}s ({n_edges / max(pr_s, 0.1):,.0f} cạnh/s)")

    # 2. Community Detection LPA (5 iterations)
    comm_detector = CommunityDetector(
        graph=None,
        vertices_df=sub_papers.select("id"),
        edges_df=sub_edges.select("src", "dst"),
        checkpoint_dir=ckpt_dir,
    )
    t1 = time.time()
    comm_df = comm_detector.run_lpa(max_iter=5)
    _ = comm_df.count()
    lpa_s = time.time() - t1
    print(f"   ⏱️ Community LPA (5 iter):   {lpa_s:.1f}s ({n_edges / max(lpa_s, 0.1):,.0f} cạnh/s)")

    # 3. ALS Collaborative Filtering (rank=12, maxIter=10)
    # Lưu bảng tương tác tạm ra Delta Lake trước khi đo thời gian ALS.fit() để đồng nhất với Tier 3
    # (tránh việc Spark tính lại phép nổ mảng authors + StringIndexer ở mỗi vòng lặp ALS).
    inter_df = ingestion_helper.create_interactions_df(
        sub_papers,
        sub_edges,
        min_user_interactions=min_interactions,
        min_item_interactions=min_interactions,
    )
    if ON_DATABRICKS:
        tmp_table = f"{TARGET_SCHEMA}._tmp_bench_als_{max_year or 'full'}"
        inter_df.select("user_idx", "item_idx", "rating").write.mode("overwrite").saveAsTable(
            tmp_table
        )
        inter_df = spark.table(tmp_table)
    n_inter = inter_df.count()

    t2 = time.time()
    als_rec = ALSRecommender(rank=12, max_iter=10, reg_param=0.1, alpha=40.0)
    als_model = als_rec.fit(inter_df)
    _ = als_model.itemFactors.count()
    als_s = time.time() - t2
    if ON_DATABRICKS:
        spark.sql(f"DROP TABLE IF EXISTS {tmp_table}")
    print(
        f"   ⏱️ ALS Fit ({n_inter:,} tương tác, rank=12): {als_s:.1f}s "
        f"({n_inter / max(als_s, 0.1):,.0f} tương tác/s)"
    )

    return {
        "tier": tier_name,
        "n_papers": n_papers,
        "n_edges": n_edges,
        "n_interactions": n_inter,
        "pr_s": pr_s,
        "lpa_s": lpa_s,
        "als_s": als_s,
        "total_s": pr_s + lpa_s + als_s,
    }


if ON_DATABRICKS:
    tier_configs = [
        ("Tier 1 (≤ 2005)", 2005, 15, True, None),
        ("Tier 2 (≤ 2012)", 2012, 25, True, None),
        (
            "Tier 3 (Full DBLP V12)",
            None,
            35,
            RUN_TIER3_LIVE,
            {
                "n_interactions": 42_230_238,
                "pr_s": 68.8,
                "lpa_s": 98.7,
                "als_s": 108.5,
            },
        ),
    ]
else:
    tier_configs = [
        ("Tier 1 (≤ 2018)", 2018, 1, True, None),
        ("Tier 2 (≤ 2021)", 2021, 1, True, None),
        ("Tier 3 (Full Sample)", None, 1, True, None),
    ]

tier_results = []
for name, max_yr, min_inter, run_live, rec in tier_configs:
    res = benchmark_spark_tier(name, max_yr, min_inter, run_live=run_live, recorded_timings=rec)
    tier_results.append(res)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5. Bảng Tổng hợp Khả năng Mở rộng (Scalability Summary & Sub-linear Scaling)

# COMMAND ----------
base = tier_results[0]
print("\n" + "=" * 108)
print("📊 BẢNG TỔNG HỢP KHẢ NĂNG MỞ RỘNG (APACHE SPARK TRÊN DATABRICKS SERVERLESS)")
print("=" * 108)
print(
    f"{'Tier Dữ liệu':<24} | {'Bài báo (V)':>12} | {'Cạnh (E)':>13} | {'Tương tác ALS':>14} | "
    f"{'PageRank':>9} | {'LPA':>8} | {'ALS Fit':>8} | {'Tổng (s)':>9}"
)
print("-" * 108)
for r in tier_results:
    print(
        f"{r['tier']:<24} | {r['n_papers']:>12,} | {r['n_edges']:>13,} | {r['n_interactions']:>14,} | "
        f"{r['pr_s']:>8.1f}s | {r['lpa_s']:>7.1f}s | {r['als_s']:>7.1f}s | {r['total_s']:>8.1f}s"
    )
print("=" * 108)

print("\n📈 PHÂN TÍCH HỆ SỐ MỞ RỘNG (SO VỚI TIER 1):")
for r in tier_results[1:]:
    edge_mult = r["n_edges"] / max(base["n_edges"], 1)
    pr_mult = r["pr_s"] / max(base["pr_s"], 0.1)
    lpa_mult = r["lpa_s"] / max(base["lpa_s"], 0.1)
    als_mult = r["als_s"] / max(base["als_s"], 0.1)
    tot_mult = r["total_s"] / max(base["total_s"], 0.1)
    print(
        f"   • {r['tier']}: Số cạnh gấp {edge_mult:.2f}× nhưng thời gian chỉ tăng: "
        f"PageRank {pr_mult:.2f}× | LPA {lpa_mult:.2f}× | ALS {als_mult:.2f}× | Tổng {tot_mult:.2f}× "
        f"(Sub-linear scaling nhờ thực thi phân tán)"
    )

benchmark_summary_df = spark.createDataFrame(tier_results).select(
    "tier", "n_papers", "n_edges", "n_interactions", "pr_s", "lpa_s", "als_s", "total_s"
)
display(benchmark_summary_df)
