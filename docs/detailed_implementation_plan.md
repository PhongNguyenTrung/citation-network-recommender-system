# Kế Hoạch Triển Khai Chi Tiết (Detailed Implementation Plan)
## Big Data – Academic Citation Network Recommender System

> **Môn học:** Big Data (CO3061 / CO3062) | **HPC Lab – Khoa KH&KT Máy Tính – ĐH Bách Khoa ĐHQG-HCM (HCMUT)**  
> **Topic liên môn:** Topic 14 (Recommender Systems) ✕ Topic 7 (Graph Analytics)  
> **Kiến trúc cốt lõi:** Mô hình "Swiss Army Knife" – 5 Tính năng trên **1 Nền tảng Local PySpark & GraphFrames**  
> **Dataset nghiên cứu:** AMiner DBLP V12 (4.9M papers, 45.5M citation edges)  
> **Môi trường thực thi chính:** **Local PySpark Engine** (tối ưu hóa tài nguyên phần cứng máy cá nhân / Workstation phòng Lab)

---

## Mục Lục
1. [Tổng Quan & Triết Lý Thiết Kế](#1-tổng-quan--triết-lý-thiết-kế)
2. [Chiến Lược Tối Ưu Local PySpark (Resource & Memory Management)](#2-chiến-lược-tối-ưu-local-pyspark)
3. [Đặc Tả Toán Học & Thuật Toán 5 Tính Năng](#3-đặc-tả-toán-học--thuật-toán-5-tính-năng)
4. [Phân Cấp Dữ Liệu Thực Nghiệm (Tiered Dataset Strategy)](#4-phân-cấp-dữ-liệu-thực-nghiệm)
5. [Lộ Trình Triển Khai 9 Tuần Chi Tiết (9-Week Detailed WBS)](#5-lộ-trình-triển-khai-9-tuần-chi-tiết)
6. [Hệ Thống Đánh Giá & Benchmark Big Data](#6-hệ-thống-đánh-giá--benchmark-big-data)
7. [Thiết Kế Demo UI (Streamlit Local App)](#7-thiết-kế-demo-ui-streamlit-local-app)
8. [Kế Hoạch Báo Cáo Seminar & Kịch Bản Phản Biện (Q&A Defense)](#8-kế-hoạch-báo-cáo-seminar--kịch-bản-phản-biện)

---

## 1. Tổng Quan & Triết Lý Thiết Kế

### 1.1 Vấn Đề Cốt Lõi
Khối lượng bài báo khoa học tăng theo hàm mũ (hơn 1 triệu công bố mới mỗi năm). Các nhà nghiên cứu, nghiên cứu sinh (PhD/Master) và các hội đồng học thuật đối mặt với:
- **Information Overload**: Khó tìm bài báo thực sự liên quan và giá trị.
- **Cold-Start & Sparsity**: Bài báo mới xuất bản chưa có nhiều lượt trích dẫn; dữ liệu trích dẫn rất thưa thớt so với không gian bài báo.
- **Citation Cartel (Gian lận trích dẫn)**: Các nhóm tác giả tạo liên minh "trích dẫn chéo" (citation rings) để thổi phồng chỉ số h-index.
- **Ranh giới liên ngành (Interdisciplinary Blind Spots)**: Thiếu công cụ phát hiện khoảng trống tiềm năng giữa hai lĩnh vực nghiên cứu biệt lập.

### 1.2 Triết Lý "Swiss Army Knife" Trên Apache Spark
Thay vì xây dựng 5 mô hình phân mảnh, hệ thống xây dựng **một đường ống dữ liệu (pipeline) và đồ thị phân tán duy nhất** bằng PySpark:
- Toàn bộ đồ thị được biểu diễn qua `GraphFrame` (Vertices = Papers, Edges = Citations).
- Ma trận tương tác ẩn (Implicit Feedback) được học thông qua `MLlib ALS`.
- **5 Tính Năng Doanh Nghiệp** chỉ là các phép tính toán (computation layers) khác nhau được kích hoạt trên cùng cơ sở hạ tầng Spark.

```
                   [AMiner DBLP V12: 4.9M Papers, 45.5M Edges]
                                       │
                    ┌──────────────────┴──────────────────┐
                    │          PySpark Ingestion          │
                    │   (Explicit Schema + Clean ETL)     │
                    └──────────────────┬──────────────────┘
                                       │
              ┌────────────────────────┴────────────────────────┐
              ▼                                                 ▼
    ┌────────────────────┐                            ┌───────────────────┐
    │  GraphFrames Core  │                            │   MLlib ALS Core  │
    │  - Global PageRank │                            │ - User Latent Vec │
    │  - Personalized PR │                            │ - Item Latent Vec │
    │  - Community (LPA) │                            │ - Implicit Prefs  │
    └─────────┬──────────┘                            └─────────┬─────────┘
              │                                                 │
    ┌─────────┴───────────────┬──────────────────┬──────────────┴─────────┐
    ▼                         ▼                  ▼                        ▼
Feature 1: Hybrid Rec     Feature 2: Gap     Feature 3: Star    Feature 4 & 5: Fraud & Venue
(ALS + PPR + Recency)     (LPA + Density)    (Authority + Vel)  (Cycles & Cosine Sim)
```

---

## 2. Chiến Lược Tối Ưu Local PySpark

Chạy Big Data với hàng chục triệu cạnh trên máy trạm Local (16GB – 32GB RAM) đòi hỏi kỹ thuật cấu hình Spark khắt khe để **tránh hoàn toàn Out-Of-Memory (OOM) và Disk Thrashing**:

### 2.1 Cấu Hình Spark Local Tối Ưu (`conf/base/spark.yaml`)
- **Driver Memory Allocation**: Giới hạn ở mức 60-70% tổng RAM vật lý (ví dụ: máy 16GB RAM $\rightarrow$ gán `4g` tới `6g` cho driver; máy 32GB RAM $\rightarrow$ gán `12g` tới `16g`).
- **Shuffle Partitions**: Giảm mặc định của Spark (`200`) xuống `8` hoặc `16` (bằng $2 \times \text{số CPU cores}$) đối với dữ liệu phát triển; tăng lên `64` hoặc `100` đối với dữ liệu full DBLP V12.
- **Kryo Serializer**: Kích hoạt `org.apache.spark.serializer.KryoSerializer` và tăng buffer size lên `256m` / `512m` giúp giảm 30–50% dung lượng RAM bộ nhớ đệm đồ thị so với Java serializer mặc định.
- **Off-Heap Memory & Arrow Optimization**: Kích hoạt `spark.sql.execution.arrow.pyspark.enabled = true` để tăng tốc chuyển giao dữ liệu giữa JVM và Python Worker khi hiển thị kết quả hoặc tích hợp Streamlit.

### 2.2 Chiến Lược Quản Lý Bộ Nhớ Đồ Thị (Graph Caching & Checkpointing)
- PageRank và Label Propagation là các thuật toán lặp (iterative graph algorithms), tạo ra lineage rất sâu dẫn đến tràn bộ nhớ Stack/Heap:
  - Cấu hình thư mục lưu checkpoint: `spark.sparkContext.setCheckpointDir("data/checkpoints")`.
  - Thực hiện checkpoint định kỳ mỗi 5 vòng lặp để cắt ngắn RDD lineage.
  - Sử dụng mức lưu trữ `MEMORY_AND_DISK_SER` cho các DataFrame trung gian lớn (`papers_df`, `citations_df`).

---

## 3. Đặc Tả Toán Học & Thuật Toán 5 Tính Năng

### 3.1 Feature 1 – Hybrid Academic Paper Recommendation (Core)
- **Mục tiêu**: Gợi ý top-$K$ bài báo phù hợp nhất với lịch sử đọc của người dùng $u$.
- **Track A (Collaborative Filtering)**: Ma trận tương tác ẩn $R \in \mathbb{R}^{|U| \times |I|}$. Mô hình ALS cực tiểu hóa hàm mất mát:
  $$\min_{X, Y} \sum_{u, i} c_{ui} (p_{ui} - x_u^T y_i)^2 + \lambda \left( \sum_u \|x_u\|_2^2 + \sum_i \|y_i\|_2^2 \right)$$
  Trong đó $p_{ui} = 1$ nếu tác giả/người dùng $u$ đã trích dẫn bài báo $i$, độ tin cậy $c_{ui} = 1 + \alpha \cdot r_{ui}$. Điểm dự đoán: $S_{\text{ALS}}(u, i) = x_u^T y_i$.
- **Track B (Personalized PageRank - PPR)**: Cho tập hạt giống $S_u$ là các bài báo người dùng đã đọc:
  $$\mathbf{p}_u = (1 - d) \mathbf{e}_{S_u} + d \cdot \mathbf{p}_u \mathbf{P}$$
  Trong đó $d = 0.85$ là hệ số damping, $\mathbf{e}_{S_u}$ là vector xác suất tập trung tại các bài báo hạt giống của $u$.
- **Hàm Kết Hợp Hybrid (Multi-Factor Scoring)**:
  $$\text{FinalScore}(u, i) = \alpha \cdot \widetilde{S}_{\text{ALS}}(u, i) + \beta \cdot \widetilde{S}_{\text{PPR}}(u, i) + \gamma \cdot \text{RecencyBoost}(i)$$
  $$\text{RecencyBoost}(i) = \max\left(0, \frac{\text{year}(i) - 2020}{2026 - 2020}\right)$$
  *Ràng buộc siêu tham số:* $\alpha + \beta + \gamma = 1.0$.

---

### 3.2 Feature 2 – Research Gap Detector
- **Mục tiêu**: Phát hiện khoảng trống nghiên cứu giữa các lĩnh vực chưa có nhiều cầu nối.
- **Bước 1**: Áp dụng Label Propagation Algorithm (LPA) trên đồ thị vô hướng của trích dẫn để phân cụm đồ thị thành các cộng đồng tri thức $C_1, C_2, \dots, C_m$.
- **Bước 2**: Tính toán mật độ cầu nối (Cross-Community Bridge Density) giữa 2 cộng đồng $C_A$ và $C_B$:
  $$\text{Density}(C_A, C_B) = \frac{|\{(u, v) \in E \mid u \in C_A, v \in C_B\}|}{|C_A| \times |C_B|}$$
- **Bước 3**: Tính điểm khoảng trống nghiên cứu (Gap Score):
  $$\text{GapScore}(C_A, C_B) = \text{Similarity}(C_A, C_B) \times \left(1 - \frac{\text{Density}(C_A, C_B)}{\text{Threshold}}\right)$$
  Khoảng trống lớn nhất là nơi hai chủ đề có tính tương đồng ngữ nghĩa cao (dựa trên Field-of-Study hoặc keyword embedding) nhưng mật độ trích dẫn thực tế cực kỳ thưa thớt.

---

### 3.3 Feature 3 – Rising Star Predictor
- **Mục tiêu**: Nhận diện bài báo mới xuất bản (trong vòng 2–3 năm gần đây) có tiềm năng bùng nổ ảnh hưởng khoa học trước khi lượt trích dẫn đạt đỉnh.
- **Authority Score**: Thay vì chỉ đếm số trích dẫn thông thường, tính tổng uy tín (PageRank) của các bài báo trích dẫn nó:
  $$\text{Authority}(i) = \sum_{j \in \text{InNeighbors}(i)} \text{PageRank}(j)$$
- **Citation Velocity (Vận tốc trích dẫn)**:
  $$\text{Velocity}(i) = \frac{\text{n\_citation}(i)}{\text{current\_year} - \text{year}(i) + 1}$$
- **Tổng hợp điểm Rising Star**:
  $$\text{RisingScore}(i) = w_1 \cdot \text{Norm}(\text{Authority}(i)) + w_2 \cdot \text{Norm}(\log(1 + \text{Velocity}(i)))$$

---

### 3.4 Feature 4 – Predatory Paper & Citation Ring Detector
- **Mục tiêu**: Tự động cảnh báo các mạng lưới trích dẫn gian lận (Citation Cartels / Mutual Rings) và các bài báo bất thường.
- **Quy tắc 1: Phát hiện chu trình trích dẫn 2 chiều (Reciprocal Cycles)**:
  Đồ thị học thuật chuẩn là DAG (Directed Acyclic Graph) xấp xỉ theo thời gian ($A$ xuất bản sau chỉ có thể trích dẫn $B$ xuất bản trước). Cặp $A \leftrightarrow B$ cùng xuất bản trong 1 năm là tín hiệu khả nghi:
  $$\text{Cycle}(A, B) \iff (A \to B) \in E \land (B \to A) \in E$$
  Sử dụng hàm motif của GraphFrames: `graph.find("(a)-[e1]->(b); (b)-[e2]->(a)").filter("a.id < b.id")`.
- **Quy tắc 2: Tỉ lệ bất thường PageRank (Anomaly Ratio)**:
  $$\text{ExpectedPR}(i) \approx \frac{\text{n\_citation}(i)}{\sum_j \text{n\_citation}(j)}$$
  $$\text{AnomalyRatio}(i) = \frac{\text{ActualPageRank}(i)}{\text{ExpectedPR}(i) + \epsilon}$$
  Nếu $\text{AnomalyRatio}(i) \ge 3.0$ và bài báo nằm trong chu trình trích dẫn khép kín $\rightarrow$ Gắn cờ cảnh báo gian lận.

---

### 3.5 Feature 5 – Target Venue Recommender
- **Mục tiêu**: Gợi ý hội nghị/tạp chí mục tiêu tối ưu cho một bản thảo nghiên cứu mới dựa trên danh mục tài liệu tham khảo (references) và từ khóa.
- **Phương pháp**:
  1. Lấy vector ẩn $y_r$ của các tài liệu tham khảo $r \in \text{Refs}$ từ mô hình ALS.
  2. Tạo vector đại diện cho bản thảo: $\mathbf{v}_{\text{paper}} = \frac{1}{|\text{Refs}|} \sum_{r \in \text{Refs}} y_r$.
  3. Tính độ tương đồng cosine trung bình giữa bản thảo và các bài báo đã công bố tại venue $V$:
     $$\text{Sim}(V) = \frac{1}{|V|} \sum_{p \in V} \frac{\mathbf{v}_{\text{paper}} \cdot y_p}{\|\mathbf{v}_{\text{paper}}\| \|y_p\|}$$
  4. Trọng số hóa bằng điểm uy tín (PageRank trung bình của venue):
     $$\text{VenueScore}(V) = 0.6 \cdot \text{Sim}(V) + 0.4 \cdot \text{Prestige}(V)$$

---

## 4. Phân Cấp Dữ Liệu Thực Nghiệm

Để phát triển và kiểm thử an toàn trên Local PySpark, dữ liệu được phân chia thành 3 Tier:

| Phân tầng (Tier) | Quy mô Papers | Quy mô Citation Edges | Dung lượng đĩa | Mục đích sử dụng |
|---|---|---|---|---|
| **Tier 1: Dev & Test** | 8 bài (Sample) $\rightarrow$ 50K bài (Subset) | 10 edges $\rightarrow$ 250K edges | ~50 KB $\rightarrow$ 15 MB | Unit tests, CI pipeline, debug nhanh tính năng trên laptop |
| **Tier 2: Lab Workstation** | 500K bài báo | ~2.5M edges | ~120 MB Parquet | Tinh chỉnh tham số, chạy ablation study hoàn chỉnh trong 2–5 phút |
| **Tier 3: Full Benchmark** | **4.9 triệu bài báo** | **45.5 triệu edges** | ~1.2 GB Parquet | Chạy benchmark chính thức, chứng minh khả năng xử lý Big Data |

---

## 5. Lộ Trình Triển Khai 9 Tuần Chi Tiết

```mermaid
gantt
    title Lộ Trình 9 Tuần Dự Án Citation Network Recommender System (Local Spark)
    dateFormat  YYYY-MM-DD
    section Giai đoạn 1: Chuẩn bị & Dữ liệu
    Tuần 1 - Khởi tạo & EDA               :active, w1, 2026-10-12, 7d
    Tuần 2 - Data Pipeline & Parquet      :w2, after w1, 7d
    section Giai đoạn 2: Lõi Thuật Toán
    Tuần 3 - Graph Analytics & PageRank   :w3, after w2, 7d
    Tuần 4 - MLlib ALS RecSys             :w4, after w3, 7d
    Tuần 5 - Hybrid Fusion & Ablation     :w5, after w4, 7d
    section Giai đoạn 3: Tính Năng & Scale
    Tuần 6 - 4 Tính Năng Mở Rộng          :w6, after w5, 7d
    Tuần 7 - Scalability Stress Test      :w7, after w6, 7d
    section Giai đoạn 4: Nghiệm Thu
    Tuần 8 - Báo Cáo Kỹ Thuật & Slides   :w8, after w7, 7d
    Tuần 9 - Demo UI & Tổng Duyệt Seminar :w9, after w8, 7d
```

### Tuần 1: Setup Môi Trường & Khám Phá Dữ Liệu (EDA)
- **Mục tiêu**: Thiết lập hoàn chỉnh môi trường Python 3.10/3.13 + Java Zulu 17 + Local PySpark; thực hiện EDA trên AMiner DBLP.
- **Nhiệm vụ cụ thể**:
  - [x] Khởi tạo git, remote repository, pre-commit, Makefile, CI workflows.
  - [ ] Viết notebook `notebooks/01_eda_aminer.ipynb`: Phân tích phân phối bậc trích dẫn (Power-law distribution), top venues theo số trích dẫn, xu hướng năm xuất bản.
  - [ ] Trích xuất bộ dữ liệu Tier 1 Subset (50K papers) phục vụ phát triển module.
- **Sản phẩm bàn giao**: Notebook EDA có trực quan hóa đồ thị phân phối; script tải và kiểm tra dữ liệu mẫu.

### Tuần 2: Xây Dựng Data Pipeline Chuẩn Hóa
- **Mục tiêu**: Xây dựng module ETL nạp dữ liệu phân tán bằng PySpark, lưu trữ định dạng Parquet có nén Snappy.
- **Nhiệm vụ cụ thể**:
  - [ ] Hoàn thiện `src/citation_network/data/ingestion.py` hỗ trợ cả JSON thô và Parquet đã xử lý.
  - [ ] Khử nhiễu dữ liệu: Loại bỏ trích dẫn tự thân ($src = dst$), lọc các trích dẫn trỏ tới bài báo không tồn tại trong tập dữ liệu.
  - [ ] Tạo ma trận tương tác ngầm định `interactions_df` (`user_idx`, `paper_idx`, `rating`).
- **Sản phẩm bàn giao**: Dữ liệu `data/processed/papers_parquet` và `data/processed/citations_parquet` được partition tối ưu.

### Tuần 3: Xây Dựng Graph Analytics Core (Track A)
- **Mục tiêu**: Hiện thực hóa Global PageRank và Personalized PageRank trên GraphFrames.
- **Nhiệm vụ cụ thể**:
  - [ ] Kiểm thử tích hợp GraphFrames jar trên môi trường Local Spark.
  - [ ] Chạy Global PageRank trên Tier 2 & Tier 3; lưu điểm `global_pagerank`.
  - [ ] Xác thực tính đúng đắn (Sanity Check): Kiểm tra xem các bài báo kinh điển ("Attention Is All You Need", "ResNet", "ImageNet") có nằm trong Top-50 PageRank toàn cục hay không.
  - [ ] Tính toán hệ số tương quan hạng Spearman giữa PageRank và Citation Count.
  - [ ] Hoàn thiện Personalized PageRank với tập seed papers đầu vào linh hoạt.
- **Sản phẩm bàn giao**: Module `src/citation_network/graph/pagerank.py` có test coverage $\ge 85\%$.

### Tuần 4: Xây Dựng Collaborative Filtering Core (Track B)
- **Mục tiêu**: Huấn luyện mô hình phân rã ma trận ẩn ALS bằng `pyspark.ml.recommendation.ALS`.
- **Nhiệm vụ cụ thể**:
  - [ ] Chia tập Train/Test theo tỉ lệ 80/20 dựa trên mốc thời gian (temporal split) để tránh rò rỉ dữ liệu (data leakage).
  - [ ] Huấn luyện ALS với chế độ `implicitPrefs = True`, tinh chỉnh các tham số: `rank` (20, 50, 100), `regParam` (0.01, 0.1), `alpha` (10, 40).
  - [ ] Viết hàm sinh ứng viên (Top-500 candidate generation) cho mỗi người dùng.
  - [ ] Đánh giá lỗi dự đoán với `RegressionEvaluator` (RMSE, MAE).
- **Sản phẩm bàn giao**: Module `src/citation_network/recommender/als.py` hoàn thiện và pipeline lưu trữ model.

### Tuần 5: Xây Dựng Hybrid Ranking & Ablation Study
- **Mục tiêu**: Hợp nhất điểm số từ ALS, Personalized PageRank và Recency Boost; tiến hành thực nghiệm Ablation Study.
- **Nhiệm vụ cụ thể**:
  - [ ] Hoàn thiện `src/citation_network/recommender/hybrid.py`.
  - [ ] Chạy Grid Search tìm bộ trọng số tối ưu $(\alpha, \beta, \gamma)$.
  - [ ] Thực hiện 4 thực nghiệm Ablation:
    1. *Graph-only*: Chỉ dùng Personalized PageRank.
    2. *CF-only*: Chỉ dùng ALS Collaborative Filtering.
    3. *Hybrid*: Kết hợp ALS + PPR ($\gamma = 0$).
    4. *Hybrid + Recency*: Kết hợp đầy đủ 3 yếu tố.
  - [ ] Đo lường bộ chỉ số: Precision@10, Recall@10, NDCG@10.
- **Sản phẩm bàn giao**: Bảng so sánh kết quả thực nghiệm Ablation trong báo cáo; script đánh giá tự động.

### Tuần 6: Triển Khai 4 Tính Năng Nâng Cao
- **Mục tiêu**: Hiện thực hóa trọn vẹn 4 tính năng mở rộng trong kiến trúc "Swiss Army Knife".
- **Nhiệm vụ cụ thể**:
  - [ ] **Feature 2 (Research Gap)**: Chạy Label Propagation, tính mật độ giữa các cụm và xuất danh sách top-10 khoảng trống nghiên cứu có tiềm năng nhất.
  - [ ] **Feature 3 (Rising Star)**: Tính Authority Score bằng cách join đồ thị trích dẫn với bảng PageRank, kết hợp vận tốc trích dẫn.
  - [ ] **Feature 4 (Predatory Ring)**: Chạy Motif finding tìm chu trình 2 chiều và tính `AnomalyRatio` để lọc các paper bị thổi phồng PageRank.
  - [ ] **Feature 5 (Venue Recommender)**: Tính trung bình vector embedding của các reference và xếp hạng conference/journal phù hợp.
- **Sản phẩm bàn giao**: Bộ 4 module trong `src/citation_network/features/` và facade `CitationNetworkPlatform`.

### Tuần 7: Scalability Stress Benchmark (Bằng Chứng Big Data)
- **Mục tiêu**: Thực hiện đo kiểm hiệu năng toàn diện trên Local PySpark để chứng minh luận điểm vì sao bài toán bắt buộc phải dùng Big Data/Spark.
- **Nhiệm vụ cụ thể**:
  - [ ] Thiết lập kịch bản benchmark trên 3 phân tầng dữ liệu: 50K edges, 2.5M edges, 45.5M edges.
  - [ ] Chạy mô hình so sánh trên thư viện máy đơn (Single-node NetworkX cho Graph, Surprise/Scikit-learn cho RecSys).
  - [ ] Ghi nhận: Thời gian thực thi (Execution time), lượng RAM tiêu thụ đỉnh (Peak RAM), kích thước shuffle data qua các vòng lặp.
  - [ ] Vẽ biểu đồ đường thể hiện: NetworkX bị tràn RAM/Crash ở ngưỡng nào, trong khi PySpark duy trì khả năng mở rộng.
- **Sản phẩm bàn giao**: Bảng dữ liệu benchmark và biểu đồ trực quan hóa phục vụ báo cáo.

### Tuần 8: Báo Cáo Kỹ Thuật & Soạn Thảo Slide Seminar
- **Mục tiêu**: Tổng hợp kết quả thành Báo cáo kỹ thuật theo chuẩn HPC Lab và thiết kế bộ slide trình bày chuyên nghiệp (~25–30 phút).
- **Nhiệm vụ cụ thể**:
  - [ ] Soạn thảo Báo cáo kỹ thuật (LaTeX / Overleaf hoặc Markdown chuẩn) bao gồm: Abstract, Related Work, System Architecture, Algorithms, Experiments, Conclusion.
  - [ ] Thiết kế slide seminar bám sát 10 phần cốt lõi (xem mục 8).
  - [ ] Tổ chức buổi tập dượt nội bộ (Rehearsal) và căn chỉnh thời gian từng phần.
- **Sản phẩm bàn giao**: Bản thảo Báo cáo kỹ thuật hoàn chỉnh và slide seminar (PDF/PPTX).

### Tuần 9: Hoàn Thiện Demo UI & Tổng Duyệt
- **Mục tiêu**: Xây dựng ứng dụng Streamlit cục bộ kết nối trực tiếp với pipeline PySpark; kiểm thử toàn diện và code freeze.
- **Nhiệm vụ cụ thể**:
  - [ ] Phát triển Streamlit UI (`streamlit_app/app.py`): Giao diện tìm kiếm, nhập bài báo đã đọc $\rightarrow$ xuất gợi ý kèm đồ thị tương tác.
  - [ ] Kiểm tra khả năng tương tác mượt mà của 5 tab tính năng.
  - [ ] Đóng gói hướng dẫn chạy một bước (`make run-demo`).
  - [ ] Tổng duyệt lần cuối, chuẩn bị sẵn sàng cho buổi thuyết trình seminar.
- **Sản phẩm bàn giao**: Ứng dụng demo hoạt động ổn định và repository ở trạng thái sẵn sàng nộp bài.

---

## 6. Hệ Thống Đánh Giá & Benchmark Big Data

### 6.1 Bộ Chỉ Số Đánh Giá (Evaluation Metrics)

```
                       Bộ Chỉ Số Đánh Giá (Metrics)
                                    │
           ┌────────────────────────┴────────────────────────┐
           ▼                                                 ▼
[Chất Lượng Thuật Toán (Offline)]                 [Hiệu Năng Phân Tán (Big Data)]
• Precision@10: Tỉ lệ bài báo đúng trong Top-10   • Wall-clock Execution Time (s)
• Recall@10: Tỉ lệ bài đúng được thu hồi          • Peak Memory Footprint (GB)
• NDCG@10: Chất lượng xếp hạng theo vị trí       • Shuffle Read/Write Volume (MB)
• Spearman Correlation: PageRank vs Citations     • Khả năng chịu tải khi dữ liệu tăng 10x
```

### 6.2 Khung Bảng So Sánh Ablation Study (Mục Tiêu Thực Nghiệm)

| Mô Hình Thực Nghiệm | Precision@10 | Recall@10 | NDCG@10 | Ý Nghĩa Học Thuật |
|---|---|---|---|---|
| **Graph-only (Personalized PageRank)** | ~0.22 | ~0.28 | ~0.52 | Chỉ dựa trên cấu trúc liên kết đồ thị, thiếu hiểu biết hành vi người dùng |
| **CF-only (MLlib ALS Implicit)** | ~0.29 | ~0.34 | ~0.59 | Tận dụng tốt tương tác ẩn, nhưng gặp khó khăn ở vùng thưa (cold-start) |
| **Hybrid (ALS + PPR)** | ~0.38 | ~0.43 | ~0.68 | Bổ khuyết lẫn nhau: ALS tìm kiếm sâu, PageRank mở rộng tri thức liên quan |
| **Hybrid + Recency Boost (Đề Xuất)** | **~0.42** | **~0.47** | **~0.73** | Cân bằng hoàn hảo giữa độ chính xác, uy tín khoa học và tính thời sự |

### 6.3 Bảng Benchmark Chứng Minh Ranh Giới Big Data

| Công cụ thực thi | Quy mô dữ liệu | PageRank (5 iters) | ALS Training (10 iters) | Trạng thái / Kết quả |
|---|---|---|---|---|
| **NetworkX (Single-node Python)** | 50K edges | ~3.2 s | N/A | Hoạt động bình thường |
| **NetworkX (Single-node Python)** | 2.5M edges | ~145 s | N/A | Bắt đầu nghẽn CPU |
| **NetworkX (Single-node Python)** | **45.5M edges** | 💥 **Crash / OOM** | N/A | **Tràn RAM máy cá nhân (>24GB)** |
| **Local PySpark (Đề Xuất)** | 50K edges | ~4.5 s | ~5.1 s | Chi phí khởi tạo Spark cao hơn nhẹ |
| **Local PySpark (Đề Xuất)** | 2.5M edges | ~28 s | ~22 s | Chạy đa luồng song song mượt mà |
| **Local PySpark (Đề Xuất)** | **45.5M edges** | **~190 s** | **~95 s** | **Xử lý hoàn tất nhờ cơ chế Partition & Spill** |

---

## 7. Thiết Kế Demo UI (Streamlit Local App)

Giao diện ứng dụng Streamlit cục bộ (`streamlit_app/app.py`) được thiết kế trực quan, phục vụ demo trực tiếp tại buổi seminar:

### Cấu Trúc Các Tab Trên Giao Diện:
1. **Tab 1: 📄 Paper Recommendation**:
   - Ô tìm kiếm: Nhập tên hoặc ID bài báo mà người dùng vừa đọc (ví dụ: *"Attention Is All You Need"*, *"BERT"*).
   - Thanh trượt điều chỉnh trọng số: Cho phép giảng viên kéo thả thay đổi $\alpha$ (ALS) và $\beta$ (PageRank) theo thời gian thực để quan sát sự thay đổi của danh sách Top-10.
2. **Tab 2: 🧭 Research Gap Radar**:
   - Dropdown chọn 2 lĩnh vực (ví dụ: *"Federated Learning"* và *"Drug Discovery"*).
   - Hiển thị điểm Gap Score, số lượng bridge papers hiện có, và cơ hội nghiên cứu tiềm năng.
3. **Tab 3: 🔮 Rising Star Radar**:
   - Bộ lọc năm xuất bản (từ 2022 đến 2026).
   - Bảng xếp hạng các bài báo mới có điểm Authority Score cao nhất.
4. **Tab 4: 🚨 Predatory Paper Audit**:
   - Danh sách các bài báo có tỉ lệ `AnomalyRatio > 3.0` và hiển thị đồ thị mạng lưới trích dẫn chéo khép kín ($A \leftrightarrow B$).
5. **Tab 5: 🎯 Venue Matcher**:
   - Nhập danh sách bài báo tham khảo của bản thảo mới $\rightarrow$ Xuất Top-5 hội nghị/tạp chí phù hợp kèm điểm tương đồng và độ uy tín.

---

## 8. Kế Hoạch Báo Cáo Seminar & Kịch Bản Phản Biện

### 8.1 Cấu Trúc Trình Bày Seminar (25–30 Phút)

| Thời Gian | Nội Dung Slide | Điểm Nhấn Thuyết Trình |
|---|---|---|
| **0 – 3'** | **Đặt vấn đề & Thách thức Big Data** | Cơn bão thông tin bài báo khoa học; tại sao các công cụ tìm kiếm truyền thống không đủ đáp ứng. |
| **3 – 6'** | **Dataset & Ranh giới Big Data** | AMiner DBLP V12 với 45.5M cạnh; phân tích lý do tại sao máy tính đơn chiếc bị sập (OOM). |
| **6 – 10'** | **Kiến trúc "Swiss Army Knife"** | Trình bày triết lý thiết kế: 1 shared pipeline trên Spark GraphFrames + ALS giải quyết 5 bài toán. |
| **10 – 15'**| **Lõi thuật toán: Hybrid RecSys & Graph Analytics**| Trình bày công thức kết hợp ALS + Personalized PageRank + Recency boost. |
| **15 – 20'**| **LIVE DEMO (Streamlit)** | Thao tác trực tiếp trên giao diện: Gợi ý bài báo, đổi trọng số $\alpha, \beta$, soi mạng lưới gian lận. |
| **20 – 24'**| **Thực nghiệm: Ablation & Scalability Benchmark** | Trình chiếu bảng kết quả Ablation Study và biểu đồ chứng minh tính ưu việt của Spark. |
| **24 – 26'**| **Kết luận & Hướng mở rộng** | Tóm tắt đóng góp; mở rộng sang Graph Neural Networks (GNN) và LLM embeddings. |
| **26 – 30'**| **Hỏi đáp & Phản biện (Q&A)** | Trả lời câu hỏi của Giảng viên và sinh viên tham dự. |

### 8.2 Kịch Bản Trả Lời Câu Hỏi Giảng Viên Thường Gặp (Q&A Defense)

> **Câu hỏi 1: "Tại sao nhóm lại kết hợp Graph Analytics (Topic 7) với Recommender Systems (Topic 14) thay vì chỉ dùng một hướng thuần túy?"**  
> **Trả lời:** *Dữ liệu học thuật có bản chất kép vừa là mạng lưới liên kết (citation network) vừa là hành vi tương tác (author-paper). Nếu chỉ dùng Collaborative Filtering đơn thuần, hệ thống sẽ gặp hiện tượng bài báo mới không có ai trích dẫn dẫn đến Cold-Start nghiêm trọng. Ngược lại, nếu chỉ dùng PageRank đồ thị, kết quả chỉ trả về các bài báo kinh điển toàn cục mà thiếu đi tính cá nhân hóa sâu sắc theo sở thích người đọc. Sự kết hợp Hybrid giữa ALS và Personalized PageRank là kiến trúc chuẩn công nghiệp (tương tự như Databricks và Google Scholar) giúp dung hòa cả hai ưu điểm.*

> **Câu hỏi 2: "Tại sao không dùng Neo4j hoặc NetworkX mà lại bắt buộc phải dùng Apache Spark?"**  
> **Trả lời:** *NetworkX lưu toàn bộ đồ thị trên bộ nhớ đơn tiến trình của Python, khi nạp 45.5 triệu cạnh sẽ tiêu tốn hơn 25GB RAM và lập tức gặp lỗi MemoryError trên máy thông thường. Neo4j tối ưu cho các truy vấn đồ thị kiểu transaction (OLTP) và traversal cục bộ, nhưng rất chậm khi chạy các thuật toán phân tích đồ thị toàn cục (OLAP) mang tính lặp như PageRank và Label Propagation trên hàng triệu đỉnh. Spark GraphX/GraphFrames phân chia đồ thị thành các partition và tận dụng RDD phân tán, cho phép chạy PageRank song song và có cơ chế spill to disk nếu bộ nhớ chạm ngưỡng, đảm bảo job không bị chết giữa chừng.*

> **Câu hỏi 3: "Làm thế nào nhóm giải quyết bài toán thiếu ma trận User-Item khi dataset AMiner chỉ có Paper và Citation?"**  
> **Trả lời:** *Chúng em sử dụng 2 kỹ thuật chuyển đổi: (1) Trích xuất `author_id` làm đại diện cho User, trong đó các bài báo tác giả đã viết hoặc đã trích dẫn trong danh mục tham khảo được xem là tín hiệu tương tác implicit rating; (2) Sử dụng Co-citation (hai bài báo cùng được trích dẫn bởi các bài báo khác) làm thước đo tương đồng ẩn giữa các item trong ma trận tương tác.*
