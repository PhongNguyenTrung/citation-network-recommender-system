# 📄 Ghi Chú Kỹ Thuật: Tập Dữ Liệu Mẫu `data/sample/raw.json`

Tài liệu này ghi chú chi tiết về nguồn gốc, cấu trúc và cách xử lý của tập dữ liệu mẫu chuẩn thực tế `data/sample/raw.json` trong dự án **Citation Network Recommender System**.

---

## 1. Nguồn Gốc và Thông Tin Tổng Quan

* **Vị trí tệp:** [`data/sample/raw.json`](../data/sample/raw.json)
* **Dung lượng:** ~231 KB (14.375 dòng).
* **Nguồn gốc:** Trích đoạn mẫu thực tế từ tệp gốc `dblp.v12.json` thuộc tập dữ liệu [Citation Network Dataset (AMiner DBLP V12)](https://www.kaggle.com/datasets/mathurinache/citation-network-dataset) trên Kaggle (tác giả: Mathurin Ache).
* **Vai trò trong dự án:** Đại diện cho cấu trúc dữ liệu thô chuẩn 100% của AMiner V12 thực tế, phục vụ kiểm thử cục bộ (local testing), xác thực pipeline và chạy thử nghiệm mà không cần tải toàn bộ tệp 12,5 GB.

---

## 2. Bản Chất và Cấu Trúc Dữ Liệu (Schema)

Tệp `raw.json` là một **mảng JSON (`[ ... ]`)**, trong đó mỗi bản ghi tương ứng với một bài báo nghiên cứu khoa học. **Không có tệp trích dẫn riêng biệt**; các liên kết trích dẫn (`citations`) nằm ngay bên trong thuộc tính `"references"` của từng bài báo.

### 2.1. Cấu trúc một bản ghi mẫu

```json
{
  "id": 1091,
  "title": "Preliminary Design of a Network Protocol Learning Tool Based on the Comprehension of High School Students: Design by an Empirical Study Using a Simple Mind Map",
  "year": 2013,
  "n_citation": 1,
  "authors": [
    {
      "name": "Makoto Satoh",
      "org": "Shinshu University",
      "id": 2312688602
    },
    {
      "name": "Ryo Muramatsu",
      "org": "Shinshu University",
      "id": 2482909946
    }
  ],
  "venue": {
    "raw": "International Conference on Human-Computer Interaction",
    "id": 1127419992,
    "type": "C"
  },
  "references": [
    2005687710,
    2018037215
  ],
  "fos": [
    {
      "name": "Telecommunications network",
      "w": 0.45139
    },
    {
      "name": "Computer science",
      "w": 0.45245
    }
  ],
  "page_start": "89",
  "page_end": "93",
  "doc_type": "Conference",
  "publisher": "Springer, Berlin, Heidelberg",
  "doi": "10.1007/978-3-642-39476-8_19",
  "indexed_abstract": {
    "IndexLength": 58,
    "InvertedIndex": { ... }
  }
}
```

### 2.2. Ý nghĩa các trường dữ liệu quan trọng

| Trường | Kiểu trong JSON | Xử lý trong Pipeline (`DataIngestionPipeline`) | Mục đích sử dụng |
|---|---|---|---|
| `id` | Số nguyên (`int`/`long`) | Ép kiểu thành `StringType` | Định danh đỉnh bài báo (Vertex ID) trên đồ thị |
| `title` | Chuỗi (`string`) | Điền giá trị mặc định `"Untitled"` nếu thiếu | Hiển thị kết quả gợi ý và phân tích |
| `authors` | Mảng các object `{name, id, org}` | Trích xuất `author.id` hoặc `author.name` | Xây dựng ma trận tương tác User-Item cho MLlib ALS |
| `venue` | Object `{raw, id, type}` | Bóc tách chuỗi `venue.raw` qua `get_json_object` | Phân tích nơi xuất bản và đề xuất Venue Recommender |
| `year` | Số nguyên (`int`) | Giữ nguyên năm hợp lệ (>0); năm không hợp lệ về `null` | Phân tích dòng thời gian, xu hướng trích dẫn và Recency score |
| `n_citation` | Số nguyên (`int`) | Điền `0` nếu null | Kiểm tra bất thường PageRank, tính tương quan Spearman |
| `references` | Mảng các số nguyên | Bung thành các cạnh có hướng `src -> dst` (`explode`) | Xây dựng đồ thị trích dẫn (Citation Network Edges) |
| `fos` | Mảng các object `{name, w}` | Fields of Study và trọng số | Phân loại đề tài nghiên cứu liên ngành |

---

## 3. Cơ Chế Xử Lý Của Ingestion Pipeline

Trong lớp [`DataIngestionPipeline`](../src/citation_network/data/ingestion.py):

1. **Đọc tệp multi-line:**
   * Vì `raw.json` là mảng JSON thụt lề nhiều dòng, `DataIngestionPipeline.load_raw_papers()` tự động phát hiện và áp dụng `spark.read.schema(...).option("multiline", "true").json(...)`.
2. **Chuẩn hóa thông tin bài báo (`extract_papers_df`):**
   * Trường `venue` được xử lý linh hoạt: nếu bắt đầu bằng dấu `{`, Spark dùng `get_json_object(..., "$.raw")` để lấy tên chuẩn; nếu là chuỗi thông thường thì giữ nguyên.
3. **Sinh đồ thị cạnh trích dẫn (`extract_citations_df` & `clean_citations_df`):**
   * Mảng `references` được bung ra thành các dòng `(src: id bài viết, dst: id bài được trích dẫn)`.
   * Bộ lọc loại bỏ tự trích dẫn (`src != dst`) và các cạnh trỏ tới bài báo không nằm trong tập dữ liệu.
4. **Sinh ma trận tương tác (`create_interactions_df`):**
   * Ghép `authors` với các bài báo họ trích dẫn để tạo ma trận `user_id -> item_id` với các chỉ mục số nguyên đặc (`user_idx`, `item_idx`) cho mô hình lọc cộng tác ALS.

---

## 4. So Sánh Với Các Tập Mẫu Khác Trong Repo

| Đặc điểm | `data/sample/sample_papers.json` | `data/sample/tier1_papers.json` | `data/sample/raw.json` ⭐ |
|---|---|---|---|
| **Số lượng** | 10 bài báo | 5.000 bài báo | Tập mẫu trích đoạn |
| **Nguồn gốc** | Mock thủ công (bài báo AI kinh điển) | Sinh tổng hợp (mô hình Barabási–Albert) | **Trích từ AMiner DBLP V12 thật trên Kaggle** |
| **Định dạng `id`** | Chuỗi `"p_001"`, `"p_002"` | Chuỗi `"tier1_0000"` | Số nguyên `1091`, `1388` (chuẩn DBLP) |
| **Định dạng `venue`** | Chuỗi đơn giản `"NeurIPS"`, `"CVPR"` | Chuỗi đơn giản | Object `{raw, id, type}` |
| **Mục đích chính** | Chạy nhanh Pytest unit tests | Stress test thuật toán đồ thị cục bộ | **Kiểm thử tính tương thích với dữ liệu thật từ Kaggle** |

---

## 5. Hướng Dẫn Sử Dụng

### Chạy pipeline qua CLI
```bash
PYTHONPATH=src python -m citation_network.pipeline.runner --data data/sample/raw.json
```

### Sử dụng trong Python / PySpark
```python
from citation_network.config.spark import SparkSessionManager
from citation_network.data.ingestion import DataIngestionPipeline

spark = SparkSessionManager().build()
pipeline = DataIngestionPipeline(spark)

# Đọc và tách thành 2 DataFrame
papers_df, citations_df = pipeline.process("data/sample/raw.json")

print(f"Số bài báo: {papers_df.count()}")
print(f"Số cạnh trích dẫn hợp lệ: {citations_df.count()}")
```
