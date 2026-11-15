# Tiến độ dự án (Progress & Plan)

File này giúp nắm nhanh: **đang ở đâu → đã làm gì → làm gì tiếp**. Cập nhật mỗi khi xong một hạng mục.

> **Cập nhật lần cuối:** 2026-11-15 · **Nhánh đang làm:** `fix/graph-signal-quality` (chưa merge vào `main`)
> · **Tuần hiện tại:** tuần 5 / 9 (kế hoạch bắt đầu 2026-10-12)

---

## 1. Trạng thái nhanh

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Ingest DBLP V12 → Delta (`papers`, `citations`) | ✅ Xong | 4.894.081 bài, 45.564.149 cạnh, giữ 100% cạnh |
| EDA (notebook 02) | ✅ Xong | Mật độ ≈ 1,9·10⁻⁶ |
| Global PageRank, PPR, LPA | ✅ Xong | PageRank ~69 s, LPA ~99 s trên Serverless; Spearman 0,8977 |
| Research gaps, reciprocal/cartel, anomalies | ✅ Xong | Đánh giá so với null model (xem mục 3) |
| Slide báo cáo & kết quả (6 trang) | ✅ Xong | `docs/report/slides_recsys.tex` & `2570047-NguyenTrungPhong-citation-network-recommeder-system.pdf` |
| **ALS Smoke Test (Notebook 04a)** | ✅ PASS cả 3 test | Test A (25,1s), Test B (35,3s, `itemFactors=OK`), Test C (46,2s) |
| **ALS (Track B) & Hybrid Code** | ✅ Xong | `42.230.238` tương tác (`430.930 user × 373.213 item`, `38,6 MB @ rank=12`), fit `108,5s` |
| **Hybrid + Ablation (`04_hybrid_recommender`)** | ✅ Xong | Full-Catalog (`373.213` bài): Cấu hình đề xuất `Exp 3 (ALS + PPR)` đạt `P@10 = 0.0333` (`8,3×` Popularity, `+78,1%` vs ALS có ý nghĩa thống kê CI 95%; `+22,0%` vs PPR chưa có ý nghĩa thống kê ở `N=150`); Recency (`Exp 4`) không cải thiện xếp hạng (`nb_4_result.md`) |
| Tầng `features/` (5 tính năng) | ✅ Đã đồng bộ | Dùng `PageRankAnalyzer`, `CommunityDetector`, `MotifAnalyzer` (chạy được trên cả Serverless & Local không cần GraphFrames) |
| **Benchmark khả năng mở rộng (`05_scalability_benchmark`)** | ✅ Xong | Cạnh tăng `6,25×` (`7,29M` → `45,56M`) nhưng tổng thời gian chỉ tăng `2,46×` (`112,4s` → `276,0s`, `nb_5_result.md`) |
| **Streamlit demo trên dữ liệu thật (`streamlit_app/app.py`)** | ✅ Xong | Giao diện ECharts Dense Dashboard (2 chế độ: Snapshot DBLP V12 & Live Databricks Serverless) |
| **Báo cáo kỹ thuật cuối kỳ (Tiếng Việt, 14 trang)** | ✅ Xong | `docs/report/final_report.tex` & `2570047-NguyenTrungPhong-BaoCaoCuoiKy-BigData.pdf` |

---

## 2. Việc tiếp theo (theo thứ tự)

- [x] **0. Dọn nhánh:** push commit `b3ee7f6`, mở PR `fix/graph-signal-quality` → `main`.
- [x] **1. Chạy thử ALS trên Databricks Serverless (`notebooks/04a_als_smoke_test.py`):**
  - **Kết quả Test A (`PASS`, 25,1s):** `als.fit(df)` + `model.transform(df)` chạy ổn định sau khi bỏ `recommendForAllUsers()`.
  - **Kết quả Test B (`PASS`, 35,3s):** `StringIndexer` + `ALS.fit` trên tập con thật (`233.813` tương tác, `16.186` user × `58.890` item, fit `14,0s`, `transform` 233.813 dòng, model ≈ `3,0 MB`, `itemFactors=OK`).
  - **Kết quả Test C (`PASS`, 46,2s):**
    - Toàn bộ DBLP V12: `3.272.179 user × 3.087.508 item` (~6,36 triệu thực thể, ~254 MB @ `rank=10`).
    - Lõi hoạt động (`≥ 20` trích dẫn): `1.005.897 user × 1.241.235 item` (~2,25M thực thể $\rightarrow$ **~89,9 MB @ `rank=10`**, hoặc lọc `≥ 35` trích dẫn để đạt **< 65 MB @ `rank=16`** dưới trần 100 MB của Serverless).
- [x] **2. Sửa Track B trong `src/citation_network/`:**
  - [x] `ingestion.py` `create_interactions_df`: thêm tham số lọc ngưỡng hoạt động (`min_user_interactions`, `min_item_interactions`) và chuẩn hóa tên tác giả.
  - [x] `als.py` `ALSRecommender`: đổi `itemCol="paper_idx"` → `"item_idx"`, bỏ phụ thuộc `recommendForAllUsers`, thêm `score_candidates()`, `recommend_for_user()`, `recommend_for_users()` dựa trên `model.transform()`.
  - [x] `hybrid.py` `HybridRanker`: chuẩn hóa điểm `als_score`, `ppr_score`, `recency_boost` về `[0, 1]` và dùng `outer join` giữa ALS và PPR.
  - [x] Viết bổ sung unit test cho `ALSRecommender` và `HybridRanker` trong `tests/test_recommender.py` và `tests/test_metrics.py`.
- [x] **3. Giao thức đánh giá:** chia theo thời gian (`SPLIT_YEAR = 2018`: `37,81M` cạnh train `< 2018`, `7,05M` cạnh test `≥ 2018 → < 2018`), bổ sung `evaluate_rankings` trong `utils/metrics.py` tính P@10, R@10, NDCG@10, HitRate@10.
- [x] **4. Notebook `04_hybrid_recommender.py` (kết quả lưu tại `nb_4_result.md`):**
  - [x] Lưu bảng `als_train_interactions`, `als_user_factors`, `als_item_factors` ra Delta Lake trên Databricks Serverless.
  - [x] Tính điểm PPR cục bộ 2 bước (1-hop trích dẫn trực tiếp + 2-hop Bibliographic Coupling + Global PageRank) và chuẩn hóa Min-Max về `[0, 1]`.
  - [x] Ablation Full-Catalog (`373.213` bài báo, `N = 150` nhà nghiên cứu lấy mẫu `xxhash64`, `68.381` cặp retrieve không cài sẵn đáp án, `Pool Recall = 21,79%`):
    - **Baseline Random ($\mathbb{E}[\text{P@10}] = 0.000038$):** `P@10 = 0.0000`, `NDCG@10 = 0.0000`, `HitRate@10 = 0.00%`
    - **Baseline Popularity:** `P@10 = 0.0040`, `NDCG@10 = 0.0041`, `HitRate@10 = 3.33%`
    - **Exp 2 (ALS-only):** `P@10 = 0.0187`, `NDCG@10 = 0.0198`, `HitRate@10 = 12.67%`
    - **Exp 1 (PPR-only):** `P@10 = 0.0273`, `NDCG@10 = 0.0314`, `HitRate@10 = 22.00%`
    - **Exp 3 (Hybrid ALS + PPR):** `P@10 = 0.0333`, `NDCG@10 = 0.0381`, `HitRate@10 = 23.33%`
    - **Exp 4 (Hybrid + Recency):** `P@10 = 0.0320`, `NDCG@10 = 0.0347`, `HitRate@10 = 24.00%`
- [x] **5. Tuần 6–7:** đồng bộ `features/` với `graph/`, benchmark theo kích thước dữ liệu (`notebooks/05_scalability_benchmark.py`), demo Streamlit trên dữ liệu thật (`streamlit_app/app.py` + `data/sample/dblp_v12_snapshot.json`).
- [x] **6. Tuần 8–9:** hoàn thiện báo cáo kỹ thuật cuối kỳ bằng tiếng Việt (`docs/report/final_report.tex`), bộ slide thuyết trình tổng kết 6 trang (`docs/report/slides_recsys.tex`), cập nhật `README.md`.

---

## 3. Changelog (mới nhất ở trên)

### 2026-11-15: Hoàn tất Hybrid Recommender, Ablation Study & Cập nhật Slide kết quả
- **Sửa Track B & Hybrid (`src/citation_network/`):**
  - `ingestion.py`: thêm lọc ngưỡng hoạt động (`min_user_interactions`, `min_item_interactions`) và chuẩn hóa tên tác giả.
  - `als.py`: sửa `itemCol="item_idx"`, thêm `set_factors()`, `score_candidates()`, `recommend_for_user()`, `recommend_for_users()` dùng tích vô hướng `zip_with` và `model.transform()` thay cho `recommendForAllUsers()`.
  - `hybrid.py`: chuẩn hóa Min-Max về `[0, 1]` cho `als_score`, `ppr_score`, `recency_boost` và dùng `outer join` giữ ứng viên cold-start.
  - `utils/metrics.py`: thêm `evaluate_rankings` tính `Precision@K`, `Recall@K`, `NDCG@K`, `HitRate@K`.
  - Đồng bộ `features/` (`platform.py`, `research_gap.py`, `predatory_detector.py`) sang `PageRankAnalyzer`, `CommunityDetector`, `MotifAnalyzer` để chạy không cần GraphFrames; bổ sung `tests/test_recommender.py`.
- **Chạy `notebooks/04_hybrid_recommender.py` trên toàn bộ DBLP V12 (Databricks Serverless):**
  - Chia theo thời gian (`SPLIT_YEAR = 2018`): `37,81M` cạnh train (`< 2018`) và `7,05M` cạnh test (`≥ 2018`).
  - Lọc lõi hoạt động (`≥ 35` trích dẫn): `42,23M` tương tác (`430.930` tác giả × `373.213` bài báo), huấn luyện ALS (`rank=12`, `38,6 MB`) trong `108,5s`, lưu Delta tables `als_train_interactions`, `als_user_factors`, `als_item_factors`.
  - Kết quả Ablation Full-Catalog (`Top-10` trên toàn bộ `373.213` bài báo, `150` nhà nghiên cứu, `68.381` cặp retrieve không cài sẵn đáp án, Paired Bootstrap `B = 10.000`, `CI 95%`): cấu hình đề xuất `Exp 3 (ALS + PPR)` đạt `P@10 = 0.0333`, `NDCG@10 = 0.0381`, `HitRate@10 = 23.33%` (gấp `8,3×` Popularity baseline `0.0040`, vượt `ALS-only` `+78,1%` có ý nghĩa thống kê với `CI 95% [+0.0047, +0.0247]`; mức chênh quan sát `+22,0%` so với `PPR-only` có `CI 95% [-0.0060, +0.0187]` chưa đạt ý nghĩa thống kê ở `N = 150`). Thêm Recency (`Exp 4`) làm giảm nhẹ `P@10` (`0.0320`) và `NDCG@10` (`0.0347`), còn `HitRate@10` (`24,0%`) chỉ hơn đúng `1/150` người nên Recency không cải thiện kết quả. Lưu chi tiết tại `nb_4_result.md`.
- **Cập nhật Slide (`docs/report/slides_recsys.tex` & PDF):** thêm Trang 4 trình bày kết quả thực nghiệm đồ thị, huấn luyện ALS, bảng Ablation Study và nhận xét phạm vi đánh giá.

### 2026-11-08: ALS Smoke Test trên Databricks Serverless & Slide giới thiệu
- Thiết lập môi trường local Databricks Connect (`Python 3.12.16`, `databricks-connect 17.3.15`, `requirements-databricks.txt`).
- Chạy `notebooks/04a_als_smoke_test.py` trên Serverless: xác nhận `StringIndexer`, `ALS.fit`, `transform`, `userFactors`, `itemFactors` hoạt động tốt; phát hiện `recommendForAllUsers` lỗi gRPC trên Spark Connect và kích thước full model (254 MB ở rank 10) vượt giới hạn 100 MB của Serverless.
- Slide giới thiệu đề tài bằng LaTeX + PDF (`docs/report/`).
- `data/sample/raw.json`: trích từ DBLP V12 thật, ghi chú trong `docs/dataset_sample_notes.md`.

### 2026-11-03: Tín hiệu đồ thị đứng vững trên DBLP V12
- **Dữ liệu:** năm giả `1899` và `1800` chuyển thành null.
- **Tác giả trùng:** cặp trích dẫn qua lại được xếp SELF-CITATION khi chung tác giả theo id **hoặc** tên chuẩn hóa
  (DBLP tách một người thành nhiều id).
- **Anomaly:** chỉ lấy đuôi 1% trong cùng năm xuất bản. Hidden gem cần ≥ 3 trích dẫn; inflation suspect cần
  ≥ 10 trích dẫn và năm ≥ 2000.
- **Research gap:** thêm `community_profiles` (năm trung vị, top venue) để phân biệt khoảng trống thật với
  hai thời kỳ của cùng một lĩnh vực.
- **Notebook:** chạy lại được từ trạng thái sạch (`RESET_DERIVED`), notebook 02/03 báo lỗi nếu thiếu bảng
  thay vì lặng lẽ dùng dữ liệu mẫu. Quy trình ghi trong `docs/runbook_real_data.md`.

### 2026-11-01: Dữ liệu thật lên Databricks (PR #5, #6)
- Đọc dump một-bản-ghi-mỗi-dòng (chia được cho nhiều task), bóc `venue.raw`.
- Notebook `00_ingest_aminer`: bronze `aminer_raw` → silver `papers`, `citations`.
- Năm thiếu giữ null thay vì 0. Spearman xử lý hạng hòa bằng hạng trung bình.
- Đánh giá reciprocal, research gap, PageRank anomaly so với null model.

### 2026-10-31: Chạy được lặp dài trên Serverless (PR #2, #3, #4)
- `LineageCheckpointer`: ghi Parquet rồi đọc lại để cắt lineage trong PageRank/LPA
  (Serverless không có `cache()` hay `setCheckpointDir`).
- LPA giữ đỉnh cô lập. Không gắn cờ bài không được trích dẫn là citation ring.

### 2026-10-10 → 10-11: Khởi tạo
- Khung repo, CI, Streamlit demo (PR #1), notebook quickstart, EDA.
- Pipeline ingest, ma trận tương tác ALS, tập benchmark tổng hợp Tier 1B.
- Graph core: PPR nhiều seed, LPA, motif.

---

## 4. Vấn đề đã biết & Trạng thái xử lý

| Vấn đề | Vị trí | Trạng thái |
|---|---|---|
| Lệch tên cột `paper_idx` / `item_idx` | `recommender/als.py` | ✅ Đã sửa (`itemCol="item_idx"`) |
| `create_interactions_df` trên dữ liệu đầy đủ | `data/ingestion.py` | ✅ Đã thêm lọc ngưỡng hoạt động & chuẩn hóa tên tác giả |
| `HybridRanker` cần `id, als_score`, chưa nối từ ALS | `recommender/hybrid.py` | ✅ Đã nối qua `ALSRecommender.score_candidates` |
| `ALSModel.recommendForAllUsers` lỗi gRPC `Stream removed` trên Serverless | `recommender/als.py` | ✅ Đã thay bằng tích vô hướng `zip_with` (`userFactors` × `itemFactors`) và `model.transform` |
| Full ALS model (6,36M thực thể) > 100 MB giới hạn Serverless | `recommender/als.py` | ✅ Đã lọc lõi hoạt động (`≥ 35` tương tác → `38,6 MB @ rank=12`) |
| Điểm không chuẩn hóa | `recommender/hybrid.py` | ✅ Đã chuẩn hóa Min-Max về `[0, 1]` |
| `features/` gọi `.pageRank`/`.labelPropagation`/`.find` trực tiếp | `features/*.py` | ✅ Đã chuyển sang `PageRankAnalyzer`, `CommunityDetector`, `MotifAnalyzer` |
| `conf/base/pipeline.yaml` không được code nào đọc | `conf/` | ⚪ Còn mở (siêu tham số truyền ở constructor) |
| `make run-sample` không có target | `Makefile` | ⚪ Còn mở (dùng lệnh runner trong `CLAUDE.md`) |
| CHANGELOG 0.1.0 ghi có RMSE/MAE | `CHANGELOG.md` | ⚪ Đã bổ sung `evaluate_rankings` (P@K, R@K, NDCG@K, HitRate@K) |

---

## 5. Tài liệu liên quan
- Kế hoạch gốc: `docs/seminar_plan.md`, `docs/detailed_implementation_plan.md`
- Kiến trúc: `docs/architecture.md`, `CLAUDE.md`
- Chạy trên Databricks: `docs/runbook_real_data.md`
- Kết quả notebook gần nhất: `nb_2_result.md`, `nb_3_result.md`, `nb_4_result.md`
