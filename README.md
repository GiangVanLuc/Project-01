# Hệ đa Agent hỗ trợ tìm hiểu bệnh tiểu đường

Ứng dụng hỏi đáp về bệnh tiểu đường, kết hợp mô hình học sâu, đồ thị tri thức, RAG và sáu Agent. Giao diện hội thoại chạy trên trình duyệt, máy chủ dùng FastAPI.

> **Chỉ dùng cho học tập.** Hệ thống không phải thiết bị y tế, chưa được thẩm định lâm sàng và không thay thế bác sĩ. Không nhập dữ liệu định danh của người bệnh.

## Chức năng

- Trả lời câu hỏi kiến thức kèm nguồn trích dẫn.
- Phân loại ba lớp (không ghi nhận, tiền tiểu đường, tiểu đường) và sàng lọc hai nhóm từ 21 chỉ số khảo sát.
- Nhắc theo ngưỡng HbA1c và đường huyết; từ chối yêu cầu về thuốc; ưu tiên cảnh báo khi có dấu hiệu khẩn cấp.
- Hiển thị nhật ký các Agent đã xử lý câu hỏi.

## Kiến trúc

```text
Trình duyệt → FastAPI → CoordinatorAgent
                          ├─ RuleAgent            kiểm tra an toàn, luôn chạy trước
                          ├─ KnowledgeAgent       TF-IDF + GraphRAG (Neo4j hoặc JSON cục bộ)
                          ├─ PredictionAgent      hai mạng MLP (PyTorch)
                          ├─ ExplanationAgent     giải thích kết quả và giới hạn
                          └─ RecommendationAgent  khuyến nghị an toàn
```

Coordinator chọn Agent theo loại câu hỏi bằng luật (`app/router.py`). Câu trả lời mặc định được ghép từ khuôn mẫu và tài liệu đã truy xuất; mô hình ngôn ngữ là tùy chọn.

## Cài đặt và chạy

Cần Python 3.11 trở lên. Trên Windows, chạy `START_WINDOWS.bat`. Cách thủ công:

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000. Tài liệu API ở `/docs`. Trọng số mô hình đã có sẵn nên không cần huấn luyện lại.

Neo4j là tùy chọn. Khi không có Neo4j, hệ thống dùng `data/kb/kb_diabet.json`.

```bash
docker compose up -d
python -m scripts.load_neo4j
```

Mật khẩu Neo4j trong `docker-compose.yml` chỉ dành cho chạy cục bộ; cần đổi nếu triển khai nơi khác.

## Dữ liệu

| Dữ liệu | Quy mô | Nguồn |
|---|---|---|
| CDC BRFSS 2015 | 253.680 bản ghi, 21 đặc trưng, 3 nhãn | UCI 891, doi: 10.24432/C53919 |
| Dữ liệu mô phỏng | 3.200 mẫu, 7 biến | Sinh bằng chương trình |
| Kho tri thức | 51 đoạn | ADA, WHO, CDC, NIDDK, Bộ Y tế |
| Đồ thị KB_diabet | 58 thực thể, 169 quan hệ, 320 đoạn, 16 nguồn | WHO và NIDDK, danh sách ở `data/kb/sources.json` |

## Kết quả

Mô hình CDC (MLP 21–64–32–3) trên 38.052 bản ghi kiểm tra:

| Phương án | Accuracy | Macro-F1 | Độ nhạy tiền tiểu đường | Độ nhạy tiểu đường |
|---|---|---|---|---|
| Luôn đoán lớp 0 | 84,24% | 0,305 | 0% | 0% |
| MLP, lấy điểm cao nhất | 82,09% | 0,455 | 0% | 52,8% |
| **MLP, có hệ số lớp (đang dùng)** | 81,58% | 0,468 | 4,2% | 50,0% |

- **Truy xuất TF-IDF:** Hit@3 đạt 11/12 trên bộ câu hỏi ban đầu và 30/30 trên bộ bổ sung.
- **GraphRAG:** độ phủ 100% trên 12 câu hỏi dùng khi phát triển. Trên 24 câu kiểm tra riêng, tìm đúng đoạn cho 14 câu; BM25 với câu hỏi dịch sang tiếng Anh đúng 20 câu (`results/graphrag_retrieval.json`).
- **An toàn:** luật và bộ phân loại nhắc nhở. Trên 60 câu cố tình diễn đạt khác với luật, 29/40 câu cần an toàn có cảnh báo (luật cũ: 1/40), không câu thường nào bị chặn (`results/safety_eval.json`). Hệ thống vẫn bỏ sót, không dùng để nhận biết cấp cứu.
- **Chọn Agent:** hai lượt thử bằng câu hỏi mới chỉ đúng 10/20 và 14/20 trước khi sửa luật.

Các bộ câu hỏi đều nhỏ và do tác giả tự soạn, nên kết quả có thể lạc quan hơn thực tế.

## Giới hạn

- Phân loại ba lớp nhận diện rất kém nhóm tiền tiểu đường. Ở chế độ sàng lọc, khoảng hai phần ba cảnh báo là báo nhầm.
- Nhãn CDC là thông tin tự khai báo; điểm của mô hình không phải xác suất mắc bệnh.
- Việc chọn Agent và nhận diện phạm vi dựa trên từ khóa, có thể sai với cách diễn đạt mới.

## Chạy lại thực nghiệm

```bash
python -m scripts.train_cdc                    # huấn luyện mô hình CDC
python -m scripts.tune_cdc                     # chọn hệ số lớp và ngưỡng sàng lọc
python -m scripts.compare_cdc --seed 2026      # so sánh với các thuật toán khác
python -m scripts.build_kb                     # tải nguồn và dựng lại đồ thị
python -m scripts.evaluate_retrieval
python -m scripts.evaluate_routing
python -m scripts.evaluate_graphrag
python -m scripts.evaluate_safety
python -m pytest -q
```

## Cấu trúc thư mục

```text
app/       máy chủ, Agent, mô hình, truy xuất, GraphRAG, giao diện web
data/      kho tri thức, đồ thị, dữ liệu CDC và dữ liệu mô phỏng
models/    trọng số mô hình mô phỏng
results/   trọng số, chỉ số và biểu đồ của các thực nghiệm
scripts/   huấn luyện, đánh giá, dựng đồ thị
tests/     kiểm thử tự động
experiments/  thí nghiệm trong tiểu luận, xem experiments/README.md
```
