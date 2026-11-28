# Khai báo dữ liệu và checkpoint — nhánh intent SLM V4

Nhánh này chỉ đóng gói tác vụ intent SLM. Không chứa detector, ảnh/nhãn detector, submission của detector, hay notebook huấn luyện detector.

## Dữ liệu của tác vụ

- `data/intent_train.csv`: dữ liệu train có nhãn do người dùng cung cấp trong workspace cho tác vụ hiện tại. Đây là nguồn gốc cho các ví dụ tác vụ; workspace không kèm thông tin giấy phép riêng.
- `data/intent_test.csv`: dữ liệu câu hỏi test do người dùng cung cấp; chỉ dùng để chuẩn bị đầu vào test, không dùng để train hoặc chọn checkpoint.
- `data/intent_slm_v4/intent_train_augmented.csv`: dẫn xuất từ `intent_train.csv` bằng `intent/augment_intent_data.py`. Gồm bản gốc, khôi phục dấu tiếng Việt, biến thể hội thoại, teencode, lỗi chính tả và câu paraphrase có nhãn được tạo cho tác vụ. Đây không phải bộ dữ liệu bên ngoài.
- `data/intent_slm_v4/intent_test_diacritized.csv`: bản chuẩn hóa dấu từ `intent_test.csv`; không dùng để train.

## Bộ dữ liệu bên ngoài dùng trong tiền huấn luyện

- Tên: **MASSIVE** (Multilingual Amazon SLU Resource Package).
- Nguồn: [AmazonScience/massive trên Hugging Face](https://huggingface.co/datasets/AmazonScience/massive), bản dữ liệu tại revision `1780c40cc36020fcd9f4e514d06eb33b0094472a`.
- File dùng: `all/train/0000.parquet`, lưu trong nhánh này tại `data/external/massive/massive-all-train.parquet`.
- Giấy phép upstream: **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Khi phân phối hoặc sử dụng, giữ ghi công Amazon.com, Inc. hoặc các đơn vị liên kết và dẫn nguồn bộ dữ liệu. [Dataset card và license upstream](https://huggingface.co/datasets/AmazonScience/massive/blob/main/LICENSE).
- Trích dẫn: Fitzgerald et al., “MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages,” ACL 2023. [Bài báo](https://aclanthology.org/2023.acl-long.235/).
- Pipeline đọc các trường `locale`, `intent`, `utt`; lấy mẫu tối đa 2.500 câu mỗi locale cho bước tiền huấn luyện. Nhãn MASSIVE chỉ huấn luyện encoder đa ngôn ngữ, không ánh xạ sang nhãn intent của tác vụ này.

## Checkpoint

- `intent/pretrained/massive_encoder_best.pt`: checkpoint encoder MASSIVE d?ng ?? kh?i t?o fine-tune V4.
- `intent/intent_slm_qa_v4/task_finetune/best.pt`: tr?ng s? FP32 t?t nh?t c?a student h?p V4; d?ng l?m ngu?n xu?t checkpoint t??ng th?ch. ??y kh?ng ph?i checkpoint kh?i t?o train.
- `intent/intent_slm_qa_v4/task_finetune/best_v2_compatible.pt`: checkpoint FP32 theo giao di?n V2, d?ng cho inference/ESP32.
- `intent/intent_slm_qa_v4/task_finetune/last.pt`: checkpoint cu?i c? optimizer state ?? resume task fine-tune.

Train V4 kh?i t?o t? encoder MASSIVE; `last.pt` d?ng ?? resume, c?n `best.pt` ???c xu?t sau fine-tune v? d?ng l?m ??u v?o cho b??c t?o b?n compatible.
Checkpoint `.pt` và parquet được commit trực tiếp trong nhánh. Notebook `train_intent_massive_pretrain.ipynb` chạy bước MASSIVE trước; notebook `train_intent_slm_qa_v4.ipynb` dùng encoder đó để fine-tune intent V4. Hai notebook tham chiếu pipeline intent; nhánh này không chứa notebook/code/checkpoint detector hoặc các notebook train intent cũ.

