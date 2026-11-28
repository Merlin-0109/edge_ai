# Khai báo dữ liệu, pipeline và phiên bản tích hợp Intent V4

Nhánh `intent-slm-v4-only` chứa model intent, dữ liệu liên quan và pipeline chuyển checkpoint sang định dạng firmware. Nhánh không chứa mã hoặc dữ liệu huấn luyện detector.

## Dữ liệu của tác vụ BTC

- `data/intent_train.csv`: dữ liệu train có nhãn do Ban tổ chức (BTC) cung cấp cho Edge AI Challenge 2026 – Lần 2 (CLB Pioneer); giữ nguyên bản gốc.
- `data/intent_test.csv`: câu hỏi test không nhãn do BTC cung cấp; không dùng để train, chọn checkpoint hoặc tạo nhãn.
- `data/intent_slm_v4/intent_train_augmented.csv`: bản tăng cường từ train bằng `intent/augment_intent_data.py`; gồm câu gốc, khôi phục dấu, biến thể hội thoại, teencode, lỗi chính tả và paraphrase có nhãn.
- `data/intent_slm_v4/intent_test_diacritized.csv`: bản chuẩn hóa dấu từ test, chỉ để chuẩn bị inference.

## Dữ liệu ngoài dùng trong tiền huấn luyện

- **MASSIVE** (Multilingual Amazon SLU Resource Package), từ [AmazonScience/massive trên Hugging Face](https://huggingface.co/datasets/AmazonScience/massive), revision `1780c40cc36020fcd9f4e514d06eb33b0094472a`.
- File `all/train/0000.parquet` được lưu tại `data/external/massive/massive-all-train.parquet`.
- License upstream: **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Khi phân phối hoặc sử dụng, ghi công Amazon.com, Inc. hoặc các đơn vị liên kết và dẫn nguồn [license](https://huggingface.co/datasets/AmazonScience/massive/blob/main/LICENSE).
- Trích dẫn: Fitzgerald et al., “MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages,” ACL 2023 ([bài báo](https://aclanthology.org/2023.acl-long.235/)).
- Pipeline đọc `locale`, `intent`, `utt`, lấy tối đa 2.500 câu mỗi locale. Nhãn MASSIVE chỉ dùng để tiền huấn luyện encoder, không ánh xạ sang nhãn tác vụ BTC.

## Pipeline từ checkpoint đến firmware

Các file pipeline nằm dưới `pipeline/`, tách biệt với thư mục model `intent/`:

- `pipeline/common.py`: chuẩn hóa text và bảng tên vật dùng chung.
- `pipeline/intent/convert_slmqa.py`: chuyển `last_v2_compatible.pt` sang TFLite INT8; hiệu chỉnh dùng câu train.
- `pipeline/intent/rules.py`: chuẩn hóa teencode trước model và luật ép `OUT_OF_SCOPE` sau model.
- `pipeline/tools/export_intent_rules.py`: xuất luật Python thành `intent_rules.h`.
- `pipeline/tools/export_firmware.py`: ghép model TFLite thành các file C++ dùng trong firmware.
- `pipeline/tools/check_intent_rules.py`: đối chiếu luật C trong firmware với Python; dùng `pipeline/tools/check_firmware_host.py`.
- `pipeline/intent/train_intent.py`: chứa `GatherEmbedding` cần cho bước convert.

Lệnh tái lập chạy từ thư mục gốc repo; cần PyTorch và TensorFlow, bước kiểm tra parity cần GCC:

```bash
python pipeline/intent/convert_slmqa.py --ckpt intent/intent_slm_qa_v4/task_finetune/last_v2_compatible.pt --data data --out runs/intent_v4_last
python pipeline/tools/export_intent_rules.py --out <repo-firmware>/main/models/intent_rules.h
python pipeline/tools/export_firmware.py --det <repo-detection>/runs/loop/r10/det_int8.tflite --intent runs/intent_v4_last/intent_slmqa_v2_int8.tflite --out <repo-firmware>/main/models
python pipeline/tools/check_intent_rules.py --fw <repo-firmware> --data data
```

Theo hướng dẫn, CRC32 mong đợi là `92c8a105` cho `intent_slmqa_v2_int8.tflite`, INT8 đạt 100% trên `intent_train.csv` và khớp PyTorch 99,95%; CRC detector tham chiếu là `c38fc357`. Tôi chưa tái tạo các CRC/độ chính xác INT8 trong lượt này vì môi trường thiếu TensorFlow. Phép đối chiếu luật C/Python đã chạy trên 9.000 câu (6.000 câu gốc + 3.000 biến thể teencode): 0 sai khác, luật ép OOS kích hoạt 1.135 câu.

## Checkpoint

- `intent/pretrained/massive_encoder_best.pt`: encoder MASSIVE khởi tạo fine-tune V4.
- `intent/intent_slm_qa_v4/task_finetune/best.pt`: trọng số tốt nhất student hẹp V4; nguồn để xuất checkpoint tương thích.
- `intent/intent_slm_qa_v4/task_finetune/best_v2_compatible.pt`: bản V2 tương thích, không phải bản firmware hiện dùng.
- `intent/intent_slm_qa_v4/task_finetune/last.pt`: checkpoint cuối có optimizer state để resume fine-tune.
- `intent/intent_slm_qa_v4/task_finetune/last_v2_compatible.pt`: checkpoint intent đang dùng cho ESP32 và đầu vào cho pipeline INT8 ở trên.

Fine-tune V4 khởi tạo từ encoder MASSIVE. `last.pt` dùng để resume; `best.pt` được tạo trong fine-tune và dùng làm nguồn xuất bản compatible. Firmware chọn `last_v2_compatible.pt`.

## Đồng bộ giữa ba repository

| Thành phần | Repository | Bản dùng |
|---|---|---|
| Detector | [edge-ai/detection-r10](https://github.com/vuvannguyen1/edge-ai/tree/detection-r10) | `runs/loop/r10/det_int8.tflite` (CRC32 `c38fc357`) |
| Intent | [edge_ai/intent-slm-v4-only](https://github.com/Merlin-0109/edge_ai/tree/intent-slm-v4-only) | `last_v2_compatible.pt` → INT8 (CRC32 `92c8a105`) |
| Firmware | [edge-ai-firmware](https://github.com/vuvannguyen1/edge-ai-firmware) | nhúng `det_model.cc`, `textcnn_model.cc` và `intent_rules.h` từ hai bản trên |

Firmware chuẩn hóa teencode/viết tắt trước khi gọi model (ví dụ `bn` → `bao nhieu` hoặc `ban`, `dt` → `dien thoai`, `ko` → `khong`). Sau khi model dự đoán, luật chỉ ép `OUT_OF_SCOPE` cho câu hỏi thuộc tính hoặc vật ngoài 7 lớp khi câu không nhắc lớp được hỗ trợ. Luật không tự biến câu ngoài phạm vi thành câu trong phạm vi.\n