# Big Data – Citation Network Recommender System
## Project & Seminar Plan

> **Môn học:** Big Data | **HPC Lab – CSE – HCMUT**
> **Topic:** Recommender Systems (Topic 14) + Graph Analytics (Topic 7)
> **Domain đã chốt:** 📚 Citation Network – "Swiss Army Knife" Platform
> **Trạng thái:** 🟢 Đã chốt hướng – đang lên kế hoạch chi tiết  
> **Tài liệu liên quan:**
> - 📘 [Kế Hoạch Triển Khai Chi Tiết (Detailed Implementation Plan)](detailed_implementation_plan.md)
> - 🏛️ [Kiến Trúc Kỹ Thuật Hệ Thống (System Architecture)](architecture.md)

---

## 1. Một Câu Tóm Tắt Dự Án

> *Mỗi ngày có hàng trăm nghìn paper mới được publish. Dùng Apache Spark (GraphX + MLlib) trên tập dữ liệu 4.9 triệu paper và 45 triệu citation edges từ AMiner/DBLP, chúng tôi xây dựng một platform gồm **5 tính năng**: gợi ý paper cá nhân hóa, phát hiện khoảng trống nghiên cứu, dự đoán paper sẽ viral, cảnh báo paper gian lận, và gợi ý venue nộp bài — tất cả trên **cùng một Spark infrastructure**. Đây chính xác là cách Google Scholar và Semantic Scholar vận hành ở quy mô production.*

---

## 2. Kiến Trúc "Swiss Army Knife" – 5 Features, 1 Pipeline

> [!IMPORTANT] Điểm mạnh cốt lõi của project
> Tất cả 5 features đều build trên **cùng một** AMiner graph + GraphX + ALS pipeline.
> Không cần train lại model từ đầu — mỗi feature chỉ thêm computation khác nhau lên cùng graph structure.

### 2.1 Sơ Đồ Tổng Thể

```
[AMiner DBLP V12: 4.9M papers, 45M citation edges]
                        │
          ┌─────────────┴─────────────┐
          │      Spark GraphX         │
          │      + MLlib ALS          │
          │   (Shared Infrastructure) │
          └─────────────┬─────────────┘
                        │
    ┌───────┬────────┬───┴────┬────────┬──────┐
    ▼       ▼        ▼        ▼        ▼
Feature 1  Feature 2  Feature 3  Feature 4  Feature 5
📄 Paper   🧭 Research  🔮 Rising   🚨 Predatory  🎯 Venue
   Rec       Gap         Star        Detector     Rec
(ALS+PPR)  (Community  (Centrality  (Cycle +    (Item
            Detection)  + Velocity)  Anomaly)   Embedding)
```

### 2.2 Feature 1 – 📄 Paper Recommendation *(Core Feature)*

**Bài toán:** Researcher đang đọc một số paper → gợi ý paper nên đọc tiếp.

```python
def recommend_papers(user_id: str, top_k: int = 10):
    # Track A: ALS Collaborative Filtering
    # "User khác có sở thích giống bạn đã đọc paper X, Y, Z"
    als_candidates = als_model.recommendForUser(user_id, 500)

    # Track B: Personalized PageRank
    # "Papers gần nhất với những gì bạn đọc trên citation graph"
    seed_papers = get_user_read_papers(user_id)
    ppr_scores  = graph.personalizedPageRank(sourceId=seed_papers,
                                             resetProbability=0.15)

    # Hybrid ranking (từ Databricks blog architecture)
    final_score = α * als_score + β * ppr_score + γ * recency_boost
    return top_k_papers(final_score)
```

```
Demo:
  Input:  User đã đọc "BERT", "GPT-2", "RoBERTa"
  Output: 1. "T5: Text-to-Text Transfer Transformer"   score: 0.94
          2. "ALBERT: Lite BERT"                        score: 0.91
          3. "XLNet: Generalized Autoregressive LM"     score: 0.89
```

---

### 2.3 Feature 2 – 🧭 Research Gap Detector

**Bài toán:** Tìm vùng nghiên cứu đang bị bỏ trống — nơi có ít paper "bridge" giữa 2 lĩnh vực tiềm năng.

```python
def find_research_gaps():
    # Bước 1: Community detection trên citation graph
    communities = graph.labelPropagation(maxIter=5)
    # → Phân 4.9M papers thành ~500 communities theo topic

    # Bước 2: Đo mật độ edges GIỮA các community pair
    cross_density = compute_cross_community_density(communities, citations_df)

    # Bước 3: Gap = topic liên quan nhưng ít bridge paper
    gaps = cross_density \
        .filter(col("topic_similarity") > 0.6)  # topics liên quan
        .filter(col("density") < 0.001)          # nhưng ít paper nối
        .orderBy("gap_score", ascending=False)
    return gaps
```

```
Demo Output:
  Gap #1: "Federated Learning" ↔ "Drug Discovery"
           Similarity: 0.78 | Bridge papers: 12 | Gap score: 0.94
           → Cơ hội: Privacy-preserving ML for clinical data

  Gap #2: "Graph Neural Networks" ↔ "Materials Science"
           Similarity: 0.71 | Bridge papers: 8  | Gap score: 0.91
           → Cơ hội: GNN for molecular property prediction
```

**Ứng dụng:** PhD students tìm đề tài, Bộ KH&CN phân bổ quỹ nghiên cứu, Lab director định hướng chiến lược R&D.

---

### 2.4 Feature 3 – 🔮 Rising Star Predictor

**Bài toán:** Paper mới publish, chưa nhiều citations — nhưng dự đoán sẽ viral trong 2–3 năm tới.

```
"Rising star" paper có 3 đặc điểm:
  1. Được cite bởi papers có PageRank CAO (dù bản thân chưa nổi)
  2. Nằm ở "betweenness" cao — bridge giữa nhiều communities
  3. Citation velocity tăng nhanh theo time window
```

```python
def predict_rising_stars(year_from: int = 2021, top_k: int = 20):
    # Authority score = sum of PageRank của papers cite nó
    authority = citations_df \
        .join(pagerank_df, citations_df.dst == pagerank_df.id) \
        .groupBy("src").agg(F.sum("pagerank").alias("authority_score"))

    # Betweenness centrality — vị trí "ngã tư" trên graph
    betweenness = graph.betweenness()

    # Citation velocity — tốc độ tăng citations gần đây
    velocity = compute_citation_velocity(citations_df, window_months=6)

    rising_score = (0.4 * normalize(authority_score) +
                    0.3 * normalize(betweenness)     +
                    0.3 * normalize(velocity))
    return new_papers.join(rising_score) \
                     .orderBy("rising_score", ascending=False) \
                     .limit(top_k)
```

```
Demo Output:
  #1 "Mamba: Linear-Time Sequence Modeling"   rising_score: 0.97
      Citations: 892 | Authority: 0.94 | Betweenness: 0.91
      → Prediction: Top-500 most cited by 2027
```

**Ứng dụng:** Quỹ đầu tư nghiên cứu, tạp chí chọn highlight paper, researcher muốn cite đúng trend.

---

### 2.5 Feature 4 – 🚨 Predatory Paper / Citation Ring Detector

**Bài toán:** Phát hiện mạng lưới "cite lẫn nhau" gian lận để thổi phồng impact score.

```
Graph bình thường (DAG):       Citation Ring (gian lận):
  A → B → C → D                 A ↔ B ↔ C ↔ A
  (directed, ít cycle)           (cycle bất thường)
                                 + PageRank >> expected từ n_citation
```

```python
def detect_predatory_papers(anomaly_threshold: float = 2.5):
    # Phát hiện citation cycles (hiếm trong academic graph hợp lệ)
    cycles  = graph.find("(a)-[e1]->(b); (b)-[e2]->(a)")
    cliques = graph.find("(a)-[]->(b); (b)-[]->(c); (c)-[]->(a)")

    # PageRank anomaly: paper gian lận có PageRank >> expected
    anomaly = pagerank_df.join(papers_df, "id") \
        .withColumn("expected_pr", col("n_citation") / total * k) \
        .withColumn("anomaly_ratio", col("pagerank") / col("expected_pr")) \
        .filter(col("anomaly_ratio") > anomaly_threshold)

    return anomaly.union(suspected_rings).distinct()
```

```
Demo Output:
  ⚠️ "Advanced ML in XYZ" (SomeJournal, 2022)
     PageRank: 0.0045 | Expected: 0.0008 | Anomaly: 5.6x
     Part of citation ring: YES (12 papers, same venue)
     → Flagged for review
```

**Ứng dụng:** IEEE/Elsevier detect gian lận, Hội đồng xét học hàm GS/PGS, chống "publish-or-perish" gian lận.

---

### 2.6 Feature 5 – 🎯 Venue Recommender

**Bài toán:** Researcher viết xong paper → nên submit tới conference/journal nào?

```python
def recommend_venue(references: list[str], keywords: list[str], top_k: int = 5):
    # Tổng hợp embedding của paper mới từ references
    ref_embeddings = [als_model.itemFactors.filter(col("id") == r)
                      for r in references]
    paper_vector = mean(ref_embeddings)

    # Tìm papers tương tự, aggregate theo venue
    venue_scores = compute_cosine_similarity(paper_vector, all_item_factors) \
        .join(papers_df, "id") \
        .groupBy("venue") \
        .agg(F.mean("similarity").alias("avg_sim"),
             F.mean("pagerank").alias("prestige")) \
        .withColumn("venue_score", 0.5*col("avg_sim") + 0.5*col("prestige")) \
        .orderBy("venue_score", ascending=False)
    return venue_scores.limit(top_k)
```

```
Demo Output:
  Input: Paper về "Distributed Graph Learning"
  #1 KDD 2024      score: 0.91  (A*, similarity: 0.89)
  #2 WWW 2024      score: 0.87  (A*, similarity: 0.85)
  #3 ICLR 2024     score: 0.84  (A*, similarity: 0.81)
  #4 IEEE TKDE      score: 0.79  (A,  similarity: 0.77)
```

**Ứng dụng:** Researcher mới, PhD năm 1, lab muốn tăng acceptance rate.

---

### 2.7 Class Interface Tổng Hợp

```python
class CitationNetworkPlatform:
    """
    Big Data Recommender System Platform – Academic Citation Network
    Stack: Spark GraphX + MLlib ALS + AMiner DBLP V12 (4.9M papers, 45M edges)
    """
    def recommend_papers(self, user_id: str,       top_k=10) -> DataFrame: ...
    def find_research_gaps(self, field: str=None)            -> DataFrame: ...
    def predict_rising_stars(self, year_from=2021, top_k=20) -> DataFrame: ...
    def detect_predatory_papers(self, threshold=2.5)         -> DataFrame: ...
    def recommend_venue(self, references, keywords, top_k=5) -> DataFrame: ...
```

---

## 3. Dataset

### 3.1 Lựa Chọn Dataset

| Dataset | Papers | Citation Edges | File Size | Nguồn | Nhận xét |
|---|---|---|---|---|---|
| **AMiner DBLP V12** ⭐ | 4.9M | **45.5M** | ~12 GB JSON | aminer.cn | **Recommended – Big Data rõ ràng** |
| AMiner DBLP V17 | 6.6M | 5.1M | ~5 GB | aminer.cn | Edges ít hơn V12 |
| AMiner Latest (2026) | 10.3M | **104M** | ~30 GB | aminer.cn | Rất lớn, cần cluster mạnh |
| Kaggle AMiner CSV | 4.9M | 45M | ~1.2 GB CSV | kaggle.com | Dễ download, pre-processed |

> [!IMPORTANT] Khuyên dùng: AMiner DBLP V12 (Kaggle version)
> - **45 triệu citation edges** → đủ để chứng minh Big Data cần Spark
> - File ~1.2 GB CSV trên Kaggle → dễ download, không cần giải nén phức tạp
> - So sánh: MovieLens 25M ratings (250 MB) << AMiner 45M edges (1.2 GB)
> - Link: https://www.kaggle.com/datasets/mathurinache/citation-network-dataset

### 2.2 Cấu Trúc Data

```json
// Mỗi record trong dblp.v12.json:
{
  "id": "2134567890",
  "title": "Attention Is All You Need",
  "authors": [{"id": "123", "name": "Vaswani, A."}],
  "venue": "NIPS",
  "year": 2017,
  "keywords": ["transformer", "attention", "NLP"],
  "fos": [{"name": "Machine Learning", "w": 0.92}],
  "references": ["1234567", "8901234", ...],  // ← danh sách paper_id được cite
  "n_citation": 85000                          // ← số lần được cite
}
```

```
Từ data trên ta xây dựng:
  Citation Graph:  paper_id ──cite──► paper_id  (45M edges)
  User-Paper Matrix: user_id × paper_id (implicit: view/download/cite)
```

### 2.3 Chiến Lược Phân Tầng Dataset (Quan Trọng Cho Demo Big Data)

```
TIER 1 – Development (tuần 1-4):
  Subset 500K papers + 2M edges → test nhanh, debug dễ

TIER 2 – Demo (tuần 5-6):
  Full DBLP V12: 4.9M papers + 45M edges → demo chính thức

TIER 3 – Scale Test (tuần 7):
  AMiner Latest: 10.3M papers + 104M edges → chứng minh scalability
```

---

## 4. Kiến Trúc Hệ Thống Chi Tiết

### 3.1 Pipeline Tổng Thể

```
[AMiner/DBLP Dataset]
  4.9M papers, 45M citations
         │
         ▼
┌────────────────────────────────────────────────────┐
│              DATA INGESTION & PREP                 │
│  PySpark: đọc JSON/CSV, parse, clean               │
│  Tạo 2 bảng: papers_df + citations_df             │
└───────────────────┬────────────────────────────────┘
                    │
         ┌──────────┴──────────┐
         │                     │
         ▼                     ▼
┌─────────────────┐   ┌─────────────────────────────┐
│  TRACK A        │   │  TRACK B                    │
│  GraphX         │   │  MLlib ALS                  │
│  (Graph-based)  │   │  (Collaborative Filtering)  │
│                 │   │                             │
│  1. Build Graph │   │  1. Build user-paper matrix │
│     nodes=paper │   │     (implicit feedback:     │
│     edges=cite  │   │      cite/view/download)    │
│                 │   │                             │
│  2. PageRank    │   │  2. Train ALS model         │
│     → Global    │   │     rank=50, maxIter=10     │
│       paper     │   │                             │
│       importance│   │  3. User embeddings         │
│                 │   │     + Item embeddings        │
│  3. Personalized│   │                             │
│     PageRank    │   │  4. Top-500 candidates      │
│     → Per-user  │   │     per user                │
│       ranking   │   │                             │
└────────┬────────┘   └──────────────┬──────────────┘
         │                           │
         └──────────┬────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────┐
│              HYBRID RANKING                        │
│                                                    │
│  final_score = α × ALS_score                       │
│              + β × PersonalizedPageRank_score      │
│              + γ × recency_boost (year >= 2020)    │
│                                                    │
│  α, β, γ: hyperparameters (tunable)               │
└───────────────────┬────────────────────────────────┘
                    │
                    ▼
┌────────────────────────────────────────────────────┐
│              FILTERING                             │
│  • Loại paper user đã đọc/cite rồi                │
│  • Loại paper không liên quan field of study      │
└───────────────────┬────────────────────────────────┘
                    │
                    ▼
         Top-10 Paper Recommendations
```

### 3.2 Chi Tiết Track A – Spark GraphX

```python
from pyspark import SparkContext
from pyspark.sql import SparkSession
from graphframes import GraphFrame  # hoặc pyspark GraphX via RDD

# 1. Tạo vertices (papers)
vertices = spark.read.parquet("papers_processed/") \
    .select("id", "title", "year", "venue", "n_citation") \
    .withColumnRenamed("id", "id")

# 2. Tạo edges (citations: src → dst)
edges = spark.read.parquet("citations_processed/") \
    .withColumnRenamed("paper_from", "src") \
    .withColumnRenamed("paper_to", "dst")
# 45 TRIỆU EDGES → cần Spark, không thể dùng networkx

# 3. Build GraphFrame
g = GraphFrame(vertices, edges)

# 4. Global PageRank (tìm paper quan trọng nhất)
pagerank_results = g.pageRank(resetProbability=0.15, tol=0.01)
paper_ranks = pagerank_results.vertices.select("id", "pagerank")
# → Paper "Attention Is All You Need" → pagerank cao nhất trong NLP

# 5. Personalized PageRank (gợi ý cho user cụ thể)
# Seed = papers user đã đọc/cite
# → RW biased về phía papers gần với interest của user
```

### 3.3 Chi Tiết Track B – Spark MLlib ALS

```python
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

# User-Paper matrix từ implicit feedback
# (user A đã cite paper B → rating = 1, weight theo số lần cite)
interactions = spark.read.parquet("user_paper_interactions/")
# Schema: userId, paperId, rating (implicit: 1-5 dựa trên hành vi)

# Train ALS
als = ALS(
    maxIter=10,
    regParam=0.01,
    rank=50,              # 50 latent factors cho paper/user
    userCol="userId",
    itemCol="paperId",
    ratingCol="rating",
    implicitPrefs=True,   # QUAN TRỌNG: dùng implicit feedback mode
    coldStartStrategy="drop"
)
model = als.fit(train)

# Generate 500 candidates/user → đưa vào Hybrid Ranking
candidates = model.recommendForAllUsers(500)
```

### 3.4 Tech Stack

| Component | Tool | Vai trò |
|---|---|---|
| **Distributed Engine** | Apache Spark 3.x | Xử lý 45M+ edges |
| **Graph Analytics** | Spark GraphX / GraphFrames | PageRank, Personalized PageRank |
| **Recommender Model** | Spark MLlib ALS | Collaborative Filtering |
| **Data Format** | Delta Lake / Parquet | Lưu trữ hiệu quả |
| **Experiment Tracking** | MLflow | Track RMSE, precision@K theo params |
| **Platform** | Databricks Community Edition | Free Spark cluster trên cloud |
| **[Optional] Demo UI** | Flask / Streamlit | Search paper → top-10 results |

---

## 4. Databricks & Spark MLlib – Vai Trò Cụ Thể

### Tại Sao Cần Databricks?

```
Bài toán: 45 triệu citation edges, 4.9 triệu papers
                    │
    Máy thường (16GB RAM):
    ├── NetworkX load graph → 💥 MemoryError
    ├── pandas xử lý JSON 12GB → 💥 RAM overflow
    └── PageRank trên 45M edges → ⏳ hàng giờ hoặc crash

    Databricks (Spark cluster):
    ├── Data chia partition → mỗi worker xử lý 1 phần
    ├── GraphX PageRank → distributed iteration ✅
    └── MLlib ALS → train song song trên nhiều node ✅
```

### Databricks Community Edition (Miễn Phí)

```
Đăng ký: https://community.cloud.databricks.com
  → 15 GB RAM cluster
  → Spark 3.x đã cài sẵn
  → MLflow tích hợp sẵn
  → Không cần cài gì trên máy local
  → Đủ để chạy DBLP V12 (45M edges)
```

### MLflow – Tracking Experiments

```python
import mlflow

with mlflow.start_run():
    # Log hyperparameters
    mlflow.log_param("rank", 50)
    mlflow.log_param("regParam", 0.01)
    mlflow.log_param("dataset", "AMiner_DBLP_V12")

    model = als.fit(train)
    rmse = evaluator.evaluate(model.transform(test))

    # Log metrics
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("precision_at_10", precision_at_10)

    # Log model
    mlflow.spark.log_model(model, "als_model")

# → Tự động vẽ biểu đồ so sánh experiments trong Databricks UI
```

---

## 5. Evaluation

### 5.1 Metrics

| Metric | Đo gì | Công thức |
|---|---|---|
| **RMSE / MAE** | Sai số dự đoán rating | √(Σ(r̂-r)²/n) |
| **Precision@K** | Trong top-K, bao nhiêu paper relevant | relevant∩topK / K |
| **Recall@K** | Bao nhiêu paper relevant nằm trong top-K | relevant∩topK / \|relevant\| |
| **NDCG@K** | Chất lượng thứ tự ranking | DCG/IDCG |
| **PageRank Correlation** | PageRank có tương quan với n_citation không? | Spearman correlation |

### 5.2 Big Data Scalability Benchmark (Quan Trọng Nhất)

```
Benchmark này là điểm mấu chốt chứng minh đây là Big Data project:

Dataset          │ Papers │  Edges  │ GraphX Time │ ALS Time │ Tool
─────────────────┼────────┼─────────┼─────────────┼──────────┼──────────
Subset 500K      │  500K  │   2M    │    ~1 min   │  ~30s    │ Spark
DBLP V12         │  4.9M  │  45M    │    ~10 min  │  ~3 min  │ Spark ✅
AMiner Latest    │  10.3M │  104M   │    ~25 min  │  ~8 min  │ Spark ✅
─────────────────┼────────┼─────────┼─────────────┼──────────┼──────────
Networkx (local) │  500K  │   2M    │   💥 crash  │  N/A     │ No Spark

→ Bảng này là bằng chứng trực quan nhất cho "tại sao cần Big Data"
```

### 5.3 Ablation Study – So Sánh Các Hướng

```
Experiment 1: Chỉ dùng PageRank (graph-only)
  → Precision@10 = ?%, NDCG@10 = ?

Experiment 2: Chỉ dùng ALS (CF-only)
  → Precision@10 = ?%, NDCG@10 = ?

Experiment 3: Hybrid (PageRank + ALS)  ← kỳ vọng tốt nhất
  → Precision@10 = ?%, NDCG@10 = ?

Experiment 4: Hybrid + Recency Boost (ưu tiên paper mới)
  → Precision@10 = ?%, NDCG@10 = ?
```

---

## 6. Kế Hoạch 9 Tuần

```
TUẦN 1: Literature & Setup
  □ Đọc: MMDS Ch.9 (Recsys) + GraphX paper + Databricks blog
  □ Setup Databricks Community Edition
  □ Download AMiner DBLP V12 từ Kaggle
  □ Khám phá cấu trúc data (EDA notebook)

TUẦN 2: Data Pipeline
  □ Parse JSON → Parquet (Spark job)
  □ Tạo papers_df: id, title, year, venue, keywords, n_citation
  □ Tạo citations_df: paper_from, paper_to (45M rows)
  □ Thống kê: citation distribution, top venues, timeline

TUẦN 3: Graph Analytics (Track A)
  □ Build GraphFrame từ papers + citations
  □ Global PageRank → tìm top-100 most influential papers
  □ Verify: "Attention Is All You Need" có PageRank cao không?
  □ Phân tích: PageRank vs n_citation (Spearman correlation)

TUẦN 4: Collaborative Filtering (Track B)
  □ Tạo user-paper interaction matrix (dùng co-citation làm proxy)
  □ Train ALS model (implicit feedback mode)
  □ Evaluate: RMSE, Precision@K
  □ Hyperparameter tuning: rank, regParam

TUẦN 5: Hybrid Ranking
  □ Kết hợp PageRank score + ALS score
  □ Tune α, β, γ weights
  □ Ablation study: so sánh 4 experiments (mục 5.3)

TUẦN 6: Scalability Benchmark
  □ Chạy pipeline trên 3 tier dataset
  □ Đo training time, memory usage
  □ Vẽ biểu đồ: dataset size vs training time

TUẦN 7: [Optional] Demo UI
  □ Streamlit app: nhập tên paper/author → top-10 gợi ý
  □ Hiển thị: title, venue, year, PageRank score, ALS score
  □ Filter theo: field of study, year range

TUẦN 8: Báo Cáo & Slides
  □ Viết báo cáo kỹ thuật (theo template HPC Lab)
  □ Chuẩn bị slides seminar (outline mục 7)
  □ Rehearsal, chỉnh sửa

TUẦN 9: Buffer & Submit
  □ Fix bugs, polish code
  □ Upload code lên GitHub
  □ Nộp báo cáo + demo
```

---

## 7. Cấu Trúc Seminar (~25–30 phút)

### 7.1 Slide Outline

| # | Phần | Nội dung key | Thời gian |
|---|---|---|---|
| 1 | **Hook** | "Mỗi ngày 500K paper mới. Làm sao tìm được paper mình cần?" | 2 phút |
| 2 | **Bài toán** | Information overload, Cold Start, Sparsity trong citation data | 3 phút |
| 3 | **Dataset** | AMiner: 4.9M papers, 45M edges – tại sao cần Spark | 2 phút |
| 4 | **Thuật toán 1: PageRank** | Ý tưởng, công thức, Personalized PageRank | 5 phút |
| 5 | **Thuật toán 2: ALS** | Matrix Factorization, implicit feedback, Spark MLlib | 4 phút |
| 6 | **Kiến trúc** | Pipeline: GraphX + ALS → Hybrid Ranking | 3 phút |
| 7 | **Demo LIVE** | Nhập paper → top-10 gợi ý, hiển thị scores | 5 phút |
| 8 | **Kết quả** | Ablation study table + Scalability benchmark chart | 3 phút |
| 9 | **Kết luận** | Hạn chế + hướng phát triển (GNN, LLM embeddings) | 2 phút |
| 10 | **Q&A** | | 5 phút |

### 7.2 Câu Hỏi GV Hay Hỏi

**Q: "Tại sao dùng PageRank cho citation network?"**
> A: PageRank ban đầu do Larry Page (Google) phát minh cho web link graph – citation graph có cấu trúc tương tự: paper A cite paper B = "bỏ phiếu" cho B. Paper được nhiều paper uy tín cite sẽ có PageRank cao. Đây chính là nguyên lý Google Scholar dùng để rank papers.

**Q: "Personalized PageRank khác Global PageRank thế nào?"**
> A: Global PageRank tính điểm quan trọng toàn cục. Personalized PageRank bổ sung một bước: random walk có xác suất "teleport" về tập seed papers của user (papers user đã đọc/cite). Kết quả là ranking thiên về papers gần với interest của từng user cụ thể.

**Q: "Làm sao có user-paper interaction khi citation data không có user?"**
> A: Đây là điểm thú vị. Chúng tôi dùng **co-citation** làm proxy: nếu paper A và paper B thường xuyên được cite cùng nhau bởi nhiều paper khác → A và B có liên quan cao. Ngoài ra, author_id trong AMiner cho phép xây dựng "author đã đọc paper nào" dựa trên danh sách references của họ.

**Q: "Big Data ở đây là gì cụ thể? Không dùng Spark có được không?"**
> A: 45 triệu edges khi load vào NetworkX (single-machine) sẽ chiếm ~20–30GB RAM và crash. PageRank trên graph đó cần hàng giờ mỗi iteration. Spark GraphX distribute graph qua nhiều node, mỗi iteration PageRank chạy song song → xử lý được. Bảng benchmark trong báo cáo minh chứng Spark fast hơn single-machine X lần.

---

## 8. Kết Nối Với Môn Học

### Overlap Với Các Topic Khác

```
Topic 7  – Graph Analytics (PageRank/Personalized PageRank + GraphX)
           ↕ KẾT HỢP
Topic 14 – Recommender Systems (Collaborative Filtering + ALS)
           ↕ PLATFORM
Spark MLlib + GraphX (từ bài giảng Spark)
Databricks (nền tảng Big Data production)
```

> [!TIP] Điểm mạnh khi trình bày
> Project này tự nhiên kết hợp **2 topics** trong môn học (7 + 14), chứng minh hiểu biết tổng thể về Big Data hơn là chỉ implement 1 thuật toán đơn lẻ.

---

## 9. Tài Liệu Tham Khảo

### Bắt Buộc Đọc
- [ ] [The PageRank Citation Ranking (Page, Brin et al.)](http://ilpubs.stanford.edu:8090/422/) ← paper gốc của Google
- [ ] [Mining of Massive Datasets – Ch.5: Link Analysis](http://www.mmds.org/) ← PageRank theory
- [ ] [Mining of Massive Datasets – Ch.9: Recommendation Systems](http://www.mmds.org/)
- [ ] [Spark GraphX Programming Guide](https://spark.apache.org/docs/latest/graphx-programming-guide.html)
- [ ] [Spark MLlib ALS Docs](https://spark.apache.org/docs/latest/ml-collaborative-filtering.html)
- [ ] [Databricks Blog: Guide to Building Online Recommendation System](https://www.databricks.com/blog/guide-to-building-online-recommendation-system)

### Nên Đọc
- [ ] [Literature Review – Recommender Systems](./literature-review-recommender-system.md) ← file trong repo
- [ ] [Comprehensive Survey RS 2017–2024](https://arxiv.org/abs/2407.13699)
- [ ] [AMiner: Mining Deep Knowledge From Big Scholar Data](https://www.aminer.cn/)

### Dataset
- [ ] [AMiner DBLP V12 – Kaggle](https://www.kaggle.com/datasets/mathurinache/citation-network-dataset) ← start here
- [ ] [AMiner Official Data Platform](https://www.aminer.cn/data)
- [ ] [Semantic Scholar API (nếu cần mở rộng)](https://api.semanticscholar.org/graph/v1)

---

## 10. Quyết Định Còn Mở

- [ ] **Demo UI**: Streamlit (nhanh hơn) hay Flask/Rails (quen hơn)?
- [ ] **User model**: dùng author_id làm user, hay simulate user từ co-citation?
- [ ] **Scale target**: demo full DBLP V12 (45M) hay push lên AMiner Latest (104M)?
- [ ] **Kết hợp Lakebase?** (từ literature review – nếu muốn giao thoa với hướng Đồ án 1)

---

*Cập nhật: 2026-09-26 | Domain: Citation Network ✅ | Dataset: AMiner DBLP V12 ✅*
*Ref: Literature Review (26 nguồn), Databricks Blog (Jake Noble), AMiner, Spark Docs*
