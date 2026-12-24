# Thí nghiệm trong tiểu luận

Chạy từ thư mục gốc của repo, sau khi cài `requirements.txt`. Kết quả nằm trong `experiments/results/`.

| Bảng, hình | Lệnh | Tệp kết quả |
|---|---|---|
| Bảng 5.3 | `python -m experiments.retrieval vi` | `retrieval_vi.json` |
| Bảng 5.4, Hình 5.4 | `python -m experiments.retrieval dev`, trên commit `7147cb5` | `retrieval_dev_7147cb5.json` |
| Bảng 5.5 | `python -m experiments.retrieval test`; dòng "trước khi sửa" xem `results/graphrag_retrieval.json` | `retrieval_test.json` |
| Bảng 5.6 | `python -m experiments.retrieval reject` | `retrieval_reject.json` |
| Bảng 6.2, Hình 6.3 | `python -m experiments.qlearning_warehouse` | `qlearning.json` |
| Bảng 6.5 | `python -m experiments.routing`, trên commit `bb497d2` | `routing_bb497d2.json` |
| Bảng 6.6 | `python -m scripts.evaluate_safety` | `results/safety_eval.json` |
| Bảng 6.7 | `python -m experiments.routing` | `routing.json` |

Bảng 5.4 và Bảng 6.5 đo phiên bản trước khi sửa GraphRAG và phần an toàn. Để chạy lại hai bảng này:

```bash
git worktree add ../old 7147cb5            # hoặc bb497d2 cho Bảng 6.5
cp -r experiments ../old/
cp data/graphrag_*_questions.json data/routing_questions_round3.json ../old/data/
cd ../old && python -m experiments.retrieval dev      # hoặc: python -m experiments.routing
```

Thời gian xử lý phụ thuộc vào máy và tải lúc đo. Với câu ngắn như nhóm an toàn, phần lớn thời gian là biên dịch lại biểu thức tìm kiếm khi kiểm tra phạm vi. Các bộ câu hỏi do người phát triển soạn, nên kết quả có thể lạc quan.
