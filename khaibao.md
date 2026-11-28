# Khai báo dữ liệu, checkpoint và phiên bản tích hợp intent SLM V4

Nhánh này đóng gói riêng tác vụ intent SLM. Không chứa detector, ảnh/nhãn detector hoặc notebook huấn luyện detector.

## Dữ liệu của tác vụ

- `data/intent_train.csv`: dữ liệu train có nhãn do người dùng cung cấp trong workspace. Workspace không kèm thông tin giấy phép riêng.
- `data/intent_test.csv`: câu hỏi test do người dùng cung cấp; chỉ dùng để chuẩn bị đầu vào test, không dùng để train hoặc chọn checkpoint.
- `data/intent_slm_v4/intent_train_augmented.csv`: dữ liệu dẫn xuất từ `intent_train.csv` bằng `intent/augment_intent_data.py`, gồm bản gốc, khôi phục dấu, biến thể hội thoại, teencode, lỗi chính tả và paraphrase có nhãn.
- `data/intent_slm_v4/intent_test_diacritized.csv`: bản chuẩn hóa dấu từ `intent_test.csv`; không dùng để train.

## Dữ liệu ngoài dùng trong tiền huấn luyện

- **MASSIVE** (Multilingual Amazon SLU Resource Package), từ [AmazonScience/massive trên Hugging Face](https://huggingface.co/datasets/AmazonScience/massive), revision `1780c40cc36020fcd9f4e514d06eb33b0094472a`.
- File `all/train/0000.parquet` được lưu tại `data/external/massive/massive-all-train.parquet`.
- License upstream: **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Khi phân phối hoặc sử dụng, ghi công Amazon.com, Inc. hoặc các đơn vị liên kết và dẫn nguồn [license](https://huggingface.co/datasets/AmazonScience/massive/blob/main/LICENSE).
- Trích dẫn: Fitzgerald et al., “MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages,” ACL 2023 ([bài báo](https://aclanthology.org/2023.acl-long.235/)).
- Pipeline đọc các trường `locale`, `intent`, `utt`, lấy tối đa 2.500 câu mỗi locale. Nhãn MASSIVE chỉ dùng cho tiền huấn luyện encoder; không ánh xạ sang nhãn intent của tác vụ này.

## Checkpoint

- `intent/pretrained/massive_encoder_best.pt`: encoder MASSIVE khởi tạo bước fine-tune V4.
- `intent/intent_slm_qa_v4/task_finetune/best.pt`: trọng số tốt nhất của student hẹp V4; nguồn để tạo checkpoint tương thích.
- `intent/intent_slm_qa_v4/task_finetune/best_v2_compatible.pt`: bản tương thích giao diện V2, không phải bản firmware ESP32 đang sử dụng.
- `intent/intent_slm_qa_v4/task_finetune/last.pt`: checkpoint cuối có trạng thái optimizer để resume fine-tune.
- `intent/intent_slm_qa_v4/task_finetune/last_v2_compatible.pt`: **bản intent đang dùng cho ESP32**.

Fine-tune V4 khởi tạo từ encoder MASSIVE. `last.pt` dùng để resume; `best.pt` được tạo trong fine-tune và dùng làm nguồn xuất bản compatible. Firmware hiện chọn `last_v2_compatible.pt`, không chọn `best_v2_compatible.pt`.

## Đồng bộ giữa ba repository

| Thành phần | Repository | Bản dùng |
|---|---|---|
| Detector | `edge-ai/detection-r10` | `r10` |
| Intent | `edge-ai/intent-slm-v4-only` | `last_v2_compatible.pt` |
| Firmware | `edge-ai-firmware` | tham chiếu đúng detector `r10` và intent `last_v2_compatible.pt` ở trên |

Notebook `train_intent_massive_pretrain.ipynb` chạy bước MASSIVE trước; `train_intent_slm_qa_v4.ipynb` fine-tune trên dữ liệu intent. Checkpoint và parquet được commit trực tiếp trong nhánh. Nhánh này không chứa checkpoint hay notebook huấn luyện detector.

## Luật intent bổ sung trong firmware

- Trước khi gọi model, firmware chuẩn hóa teencode và viết tắt bằng bảng `TEEN` trong `rules.py` (`rewrite`).
- Sau khi model dự đoán, firmware có thể ép `OUT_OF_SCOPE` cho câu hỏi thuộc tính của vật thể hoặc câu hỏi về vật ngoài 7 lớp khi không nhắc lớp được hỗ trợ (`oos_rule`). Luật này không tự biến câu hỏi ngoài phạm vi thành câu hỏi trong phạm vi.
- `export_intent_rules.py` xuất các bảng luật sang header C cho firmware; `check_intent_rules.py` đối chiếu kết quả luật Python với firmware C trên câu gốc và biến thể teencode.
- Đây là luật chuẩn hóa/guardrail của firmware ở thời điểm inference, tách biệt với checkpoint SLM và dữ liệu train.
