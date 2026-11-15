# Runbook: Chạy pipeline trên Databricks với dữ liệu thật (DBLP V12)

Quy trình chuẩn để chạy lại toàn bộ pipeline từ file thô đến kết quả phân tích đồ thị, trên Databricks
Free Edition (Serverless, catalog `workspace.default`).

## Tổng quan

| Bước | Notebook | Đọc | Ghi |
|---|---|---|---|
| 1 | `00_ingest_aminer` | `/Volumes/workspace/default/raw/dblp.v12.json` | `aminer_raw`, `papers`, `citations` |
| 2 | `02_eda_aminer` | `papers`, `citations` | (chỉ thống kê) |
| 3 | `03_graph_analytics` | `papers`, `citations` | `global_pagerank`, `communities`, `pagerank_anomalies` |
| 4 | `04_hybrid_recommender` | `papers`, `citations`, `global_pagerank`, `communities`, `pagerank_anomalies` | `als_train_interactions`, `als_user_factors`, `als_item_factors` |
| 5 | `05_scalability_benchmark` | `papers`, `citations`, `als_train_interactions` | (chỉ đo thời gian & thông lượng 3 tầng quy mô) |

`01_databricks_quickstart` chỉ chạy trên dữ liệu mẫu trong repo, độc lập với các bước trên.

Trên Databricks, notebook 02 và 03 **báo lỗi nếu chưa có bảng** `papers`/`citations`, không tự chuyển
sang dữ liệu mẫu.

## Chuẩn bị (một lần)

1. **Git folder**: Workspace → Create → Git folder, trỏ tới repo của nhóm.
2. **File thô**: `dblp.v12.json` (khoảng 12,5 GB, tải từ Kaggle dataset
   `mathurinache/citation-network-dataset`) nằm ở `/Volumes/workspace/default/raw/dblp.v12.json`.
   Notebook 00 tự tạo Volume `raw` nếu chưa có, và dừng kèm hướng dẫn nếu thiếu file.

## Chạy lại toàn bộ

### Bước 0: Cập nhật code
1. Mở Git folder → chọn nhánh cần chạy → **Pull**.
2. Notebook import code từ `src/`, mà Python giữ module đã import trong bộ nhớ. Sau khi pull, ở **mỗi**
   notebook sắp chạy, chọn **Detach & re-attach** compute (hoặc chạy `dbutils.library.restartPython()`)
   rồi mới **Run all**. Nếu bỏ qua bước này, notebook vẫn chạy code cũ.

### Bước 1: `00_ingest_aminer` → Run all
- `RESET_DERIVED = True` (mặc định): xoá 6 bảng dẫn xuất và checkpoint cũ trong Volume `checkpoints`.
  File thô được giữ nguyên.
- Kết quả mong đợi:

  | Chỉ số | Giá trị |
  |---|---|
  | `papers` | 4.894.081 bài |
  | `citations` | 45.564.149 cạnh |
  | Tỷ lệ cạnh giữ lại | 100,00% |
  | Thiếu năm | ≥ 1.263 bài (năm giả 1800 và 1899 đã chuyển thành null) |

- Đọc danh sách **bài có năm trước 1900** ở cuối notebook. Nếu tiêu đề cho thấy năm không khớp,
  thêm năm đó vào `_PLACEHOLDER_YEARS` trong `src/citation_network/data/ingestion.py` rồi chạy lại từ bước 0.

### Bước 2: `02_eda_aminer` → Run all
Kiểm tra: dòng `📂 Sử dụng bảng Delta`, phân phối bậc, `n_citation` so với In-Degree, độ trễ trích dẫn,
`fos`, độ thưa thớt (mật độ ≈ 1,9·10⁻⁶).

### Bước 3: `03_graph_analytics` → Run all
- Thời gian tham khảo: Global PageRank khoảng 70 giây, LPA khoảng 100 giây.
- Ghi lại các bảng `global_pagerank`, `communities`, `pagerank_anomalies`.
- Cảnh báo `No Partition Defined for Window operation` ở bước Spearman là bình thường.

### Bước 4: `04_hybrid_recommender` → Run all
- Chia dữ liệu theo mốc năm `SPLIT_YEAR = 2018` (`37,81M` cạnh train `< 2018`, `7,05M` cạnh test `≥ 2018`).
- Xây dựng ma trận tương tác lõi hoạt động (`≥ 35` trích dẫn: `430.930` tác giả × `373.213` bài báo) và huấn luyện ALS (`rank = 12`, `38,6 MB`, khoảng 109 giây), ghi ra các bảng `als_train_interactions`, `als_user_factors`, `als_item_factors`.
- Thực hiện Ablation Study 4 cấu hình (`PPR-only`, `ALS-only`, `Hybrid ALS+PPR`, `Hybrid+Recency`) trên `150` nhà nghiên cứu và minh họa 5 tính năng của hệ thống.

## Khi nào chạy lại bước nào

| Thay đổi | Chạy lại |
|---|---|
| `src/citation_network/data/` (ingest, làm sạch, năm, venue) | Bước 0 → 1 → 2 → 3 → 4 |
| `src/citation_network/graph/` (PageRank, LPA, motif, gap) | Bước 0 → 3 → 4 |
| `src/citation_network/recommender/` (ALS, Hybrid) | Bước 0 → 4 |
| Chỉ sửa một notebook | Bước 0 → notebook đó |

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `FileNotFoundError: Không tìm thấy file thô` | Upload `dblp.v12.json` vào Volume `raw` |
| `RuntimeError: Chưa có bảng ...` (notebook 02/03) | Chạy notebook 00 trước |
| Kết quả không đổi sau khi pull | Chưa detach & re-attach compute (bước 0) |
