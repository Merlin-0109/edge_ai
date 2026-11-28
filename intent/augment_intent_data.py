"""Create accent-restored and colloquial/typo variants for intent training.

Only labelled train rows are augmented. The unlabeled test copy receives
deterministic accent restoration only and is never read by the trainer.
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import pandas as pd
from intent.intent_slm_qa_v2 import template_key


# Longest phrases first. The source corpus is Vietnamese without diacritics.
PHRASES = {
    "cho toi hoi": "cho tôi hỏi", "cho minh hoi": "cho mình hỏi",
    "xin cho hoi": "xin cho hỏi", "xin hoi": "xin hỏi",
    "ban oi": "bạn ơi", "ban cho minh biet": "bạn cho mình biết",
    "ban co the": "bạn có thể", "mat ban": "mặt bàn", "tren ban": "trên bàn",
    "chiec ban": "chiếc bàn", "len ban the": "lên bàn thế",
    "len ban": "lên bàn", "khong the": "không thế", "the nao": "thế nào",
    "nhu the nao": "như thế nào", "khac nhau": "khác nhau", "ngoai troi": "ngoài trời",
    "dang mua": "đang mưa", "cai vi": "cái ví", "phan nao": "phần nào",
    "giup minh": "giúp mình", "giup toi": "giúp tôi", "ve phia": "về phía",
    "tren mat ban": "trên mặt bàn", "dong xu": "đồng xu", "ca phe": "cà phê",
    "tra nhi": "trà nhỉ", "co mat": "có mặt", "co mat trong": "có mặt trong",
    "tai sao": "tại sao", "co mua": "có mưa", "doan thu": "đoán thử",
    "sang trai": "sang trái", "hom nay": "hôm nay", "ngay nao": "ngày nào",
    "xe oto do choi": "xe ô tô đồ chơi", "o to do choi": "ô tô đồ chơi",
    "dien thoai di dong": "điện thoại di động", "chuot may tinh": "chuột máy tính",
    "coc uong nuoc": "cốc uống nước", "binh nuoc": "bình nước",
    "chai nuoc": "chai nước", "thung giay": "thùng giấy", "hop giay": "hộp giấy",
    "quyen sach": "quyển sách", "cuon sach": "cuốn sách", "xe do choi": "xe đồ chơi",
    "do vat": "đồ vật", "do dung": "đồ dùng", "mon do": "món đồ",
    "nhom mon do": "nhóm món đồ", "nhom do vat": "nhóm đồ vật",
    "vat the": "vật thể", "doi tuong": "đối tượng", "nhan dien": "nhận diện", "loai vat the": "loại vật thể",
    "loai doi tuong": "loại đối tượng", "cac doi tuong": "các đối tượng",
    "nhung loai": "những loại", "nhom vat the": "nhóm vật thể",
    "gan nhan": "gắn nhãn", "duoc gan nhan": "được gắn nhãn",
    "bao nhieu": "bao nhiêu", "so luong": "số lượng", "tong so": "tổng số",
    "may loai": "mấy loại", "co may": "có mấy", "tat ca may": "tất cả mấy",
    "tong cong may": "tổng cộng mấy",
    "co tat ca": "có tất cả", "it nhat": "ít nhất", "xuat hien": "xuất hiện",
    "hien dien": "hiện diện", "co thay": "có thấy", "nhin thay": "nhìn thấy",
    "trong buc anh nay": "trong bức ảnh này", "trong buc anh": "trong bức ảnh",
    "buc anh": "bức ảnh", "khung hinh": "khung hình", "hinh anh": "hình ảnh",
    "trong hinh": "trong hình", "trong anh": "trong ảnh", "trong canh": "trong cảnh",
    "vi tri ngang": "vị trí ngang", "vi tri": "vị trí", "theo chieu ngang": "theo chiều ngang",
    "ben trai": "bên trái", "ben phai": "bên phải", "o ben nao": "ở bên nào",
    "o dau": "ở đâu", "trai, giua hay phai": "trái, giữa hay phải",
    "hay cho biet": "hãy cho biết", "tra loi": "trả lời", "ngoi nha": "ngôi nhà",
    "phia nao": "phía nào", "nam o": "nằm ở", "o giua": "ở giữa",
    "duoc lam bang": "được làm bằng", "go hay nhua": "gỗ hay nhựa",
    "giai thich": "giải thích", "thuat toan": "thuật toán", "la gi": "là gì",
    "cho biet": "cho biết", "hay dem": "hãy đếm", "xin dem": "xin đếm",
    "dem so": "đếm số", "dem xem": "đếm xem", "so con": "số con",
    "con gau bong": "con gấu bông", "con chim": "con chim", "con cho": "con chó",
    "con meo": "con mèo", "cay nen": "cây nến", "qua tao": "quả táo",
}
PHRASES = sorted(PHRASES.items(), key=lambda item: len(item[0]), reverse=True)

WORDS = {
    "toi": "tôi", "minh": "mình", "hoi": "hỏi", "xin": "xin", "cho": "cho",
    "ban": "bạn", "oi": "ơi", "trong": "trong", "buc": "bức", "anh": "ảnh",
    "hinh": "hình", "canh": "cảnh", "nay": "này", "kia": "kia", "co": "có",
    "bao": "bao", "nhieu": "nhiều", "so": "số", "luong": "lượng", "tong": "tổng",
    "vat": "vật", "the": "thể", "doi": "đối", "tuong": "tượng", "do": "đồ", "kieu": "kiểu",
    "dung": "dùng", "mon": "món", "nhom": "nhóm", "loai": "loại", "cac": "các",
    "nhung": "những", "mot": "một", "it": "ít", "nhat": "nhất", "xuat": "xuất",
    "hien": "hiện", "dien": "diện", "dem": "đếm", "thay": "thấy", "tim": "tìm",
    "duoc": "được", "gan": "gắn", "nhan": "nhãn", "chai": "chai", "nuoc": "nước",
    "binh": "bình", "thung": "thùng", "giay": "giấy", "hop": "hộp", "quyen": "quyển",
    "cuon": "cuốn", "sach": "sách", "chuot": "chuột", "may": "máy", "dien": "điện",
    "thoai": "thoại", "oto": "ô tô", "xe": "xe", "choi": "chơi", "coc": "cốc",
    "tach": "tách", "uong": "uống", "smartphone": "smartphone", "nam": "nằm", "o": "ở",
    "cai": "cái", "mat": "mặt",
    "ben": "bên", "trai": "trái", "giua": "giữa", "phai": "phải", "phia": "phía",
    "vi": "vị", "tri": "trí", "theo": "theo", "chieu": "chiều", "ngang": "ngang",
    "phan": "phần", "nao": "nào", "hay": "hay", "la": "là", "khong": "không",
    "xem": "xem", "chua": "chứa", "nhin": "nhìn", "thuat": "thuật", "giai": "giải",
    "thich": "thích", "go": "gỗ", "nhua": "nhựa", "tren": "trên", "len": "lên",
    "ai": "ai", "da": "đã", "de": "để", "cac": "các", "tat": "tất", "ca": "cả",
    "con": "con", "it": "ít", "nhat": "nhất", "roi": "rồi", "nhi": "nhỉ",
    "qua": "quả", "tao": "táo", "cay": "cây", "nen": "nến", "gau": "gấu", "bong": "bông",
    "duoi": "dưới", "tren": "trên", "ngay": "ngày", "bang": "bằng", "voi": "với",
    "khac": "khác", "lop": "lớp", "cua": "của", "biet": "biết", "nhau": "nhau",
    "tinh": "tính", "chung": "chúng", "dong": "đồng", "cong": "cộng", "dat": "đặt",
    "chiec": "chiếc", "giup": "giúp", "xac": "xác", "dinh": "định", "mep": "mép",
    "phong": "phòng", "ve": "về", "vung": "vùng", "lieu": "liệu", "liet": "liệt",
    "ke": "kê", "trung": "trung", "ton": "tồn", "phat": "phát", "day": "đây",
    "gio": "giờ", "rieng": "riêng", "chinh": "chính", "bat": "bất", "chup": "chụp",
    "cau": "câu", "chu": "chữ", "tieng": "tiếng", "ngoai": "ngoài", "hom": "hôm",
    "troi": "trời", "nha": "nha", "su": "sự", "viet": "viết", "nguoi": "người",
    "dia": "địa", "thia": "thìa", "chuyen": "chuyển", "cuoi": "cuối", "mau": "màu",
    "ten": "tên", "dich": "dịch", "cam": "cảm", "bi": "bị", "meo": "mèo",
    "chuoi": "chuỗi", "khach": "khách", "mu": "mũ", "keo": "kéo", "be": "bé",
    "gia": "giá", "danh": "dành", "tre": "trẻ", "quat": "quạt", "nau": "nấu",
    "but": "bút", "phe": "phê", "rong": "rộng", "banh": "bánh", "mi": "mì",
    "chay": "chạy", "vao": "vào", "kinh": "kính", "man": "màn", "ngu": "ngủ",
    "hat": "hạt", "that": "thật", "cuc": "cục", "sap": "sắp", "xep": "xếp",
    "chau": "chậu", "thuoc": "thuốc", "thoi": "thôi", "tiet": "tiết", "them": "thêm",
    "han": "hạn", "sac": "sạc", "can": "cần", "tang": "tầng", "mai": "mái",
    "mo": "mở", "tu": "tủ", "tran": "trần", "nang": "nắng", "pho": "phố",
    "khoa": "khóa", "thuy": "thủy", "noi": "nồi", "tien": "tiền", "thi": "thì",
    "nhiet": "nhiệt", "thuong": "thường", "hieu": "hiệu", "tuoi": "tươi", "lanh": "lạnh",
    "san": "sàn", "lat": "lát", "gach": "gạch", "khan": "khăn", "bai": "bài",
    "tram": "trăm", "tet": "Tết", "xuoc": "xước", "vang": "vàng", "ghe": "ghế",
    "vay": "vậy", "ha": "hả", "dang": "đang", "lam": "làm",
}

CASUAL_PREFIXES = ["Ê, ", "Ủa, ", "Đùa ơi, ", "Nè, ", "Bạn ơi, "]
TEEN_REPLACEMENTS = [
    ("bao nhiêu", "nhiu"), ("không", "hông"), ("không", "ko"),
    ("được", "dc"), ("mình", "mik"), ("vậy", "zậy"), ("gì", "j"),
]
TYPO_REPLACEMENTS = [
    ("bao nhiêu", "bao nhie"), ("không", "khong"), ("trong", "trng"),
    ("xuất hiện", "suất hiện"), ("vị trí", "vị tri"), ("đối tượng", "đối tương"),
]


def _replace_phrase(text: str, source: str, target: str) -> str:
    pattern = re.compile(r"(?<!\w)" + re.escape(source) + r"(?!\w)", re.IGNORECASE)
    def repl(match):
        value = target
        if match.group(0)[:1].isupper():
            value = value[:1].upper() + value[1:]
        return value
    return pattern.sub(repl, text)


def restore_accents(text: str) -> str:
    out = str(text)
    for source, target in PHRASES:
        out = _replace_phrase(out, source, target)
    for source, target in sorted(WORDS.items(), key=lambda item: len(item[0]), reverse=True):
        out = _replace_phrase(out, source, target)
    # Resolve the high-frequency máy/mấy ambiguity from local syntax.
    out = re.sub(r"\b(có|tất cả|tổng cộng) máy (?=(chai|thùng|quyển|cuốn|cốc|tách|hộp|điện thoại|đồ vật|vật|chuột))",
                 r"\1 mấy ", out, flags=re.IGNORECASE)
    out = re.sub(r"\blà máy\b", "là mấy", out, flags=re.IGNORECASE)
    return out


def _with_prefix(text: str, prefix: str) -> str:
    body = text.strip()
    if body:
        body = body[0].lower() + body[1:]
    return prefix + body


def _replace_first(text: str, pairs, source_id: str) -> str:
    # Stable variant choice across runs and platforms.
    available = [(src, dst) for src, dst in pairs
                 if re.search(r"(?<!\w)" + re.escape(src) + r"(?!\w)", text, flags=re.IGNORECASE)]
    if not available:
        return text
    idx = sum(source_id.encode("utf-8")) % len(available)
    src, dst = available[idx]
    return _replace_phrase(text, src, dst)


def build_augmented_train(train_csv: Path) -> pd.DataFrame:
    source = pd.read_csv(train_csv).dropna(subset=["question", "intent"])
    rows = []
    for row in source.itertuples(index=False):
        question_id = str(row.question_id)
        source_id = template_key(str(row.question)) or question_id
        original = str(row.question)
        accented = restore_accents(original)
        variants = [
            ("original", original),
            ("accented", accented),
            ("colloquial", _with_prefix(accented, CASUAL_PREFIXES[sum(source_id.encode()) % len(CASUAL_PREFIXES)])),
            ("teencode", _replace_first(accented, TEEN_REPLACEMENTS, source_id)),
            ("typo", _replace_first(accented, TYPO_REPLACEMENTS, source_id)),
        ]
        # Add light conversational endings on one deterministic style variant.
        casual = variants[2][1]
        if casual.endswith("?"):
            casual = casual[:-1] + " vậy nhỉ?"
        elif casual.endswith("."):
            casual = casual[:-1] + " vậy nha."
        else:
            casual += " nha"
        variants.append(("colloquial_suffix", casual))
        for variant_id, (variant, question) in enumerate(variants):
            rows.append({"question_id": f"{question_id}__{variant_id}", "source_id": source_id,
                         "variant": variant, "question": question, "intent": str(row.intent).upper()})
    synthetic = [
        ("Đùa ơi, đoán xem được nhiêu vật?", "COUNT"),
        ("Ê, trong hình có mấy thứ vậy?", "COUNT"),
        ("Nhìn hình đoán thử coi có tất cả bao nhiêu đồ vật?", "COUNT"),
        ("Ảnh này tổng cộng có nhiêu món vậy?", "COUNT"),
        ("Trong hình có mấy vật thể?", "COUNT"),
        ("Cho mình hỏi có mấy vật thể trong ảnh vậy?", "COUNT"),
        ("Đếm được nhiêu đồ vật vậy?", "COUNT"),
        ("Đoán xem trong ảnh có bao nhiêu thứ.", "COUNT"),
        ("Mấy đối tượng xuất hiện trong hình?", "COUNT"),
        ("Tổng cộng có bao nhiêu món đồ?", "COUNT"),
        ("Ê, hình này có nhiêu chai vậy?", "COUNT"),
        ("Ủa, trong hình có thấy đồ vật nào không ta?", "EXIST"),
        ("Trong ảnh có món đồ nào xuất hiện không vậy?", "EXIST"),
        ("Đùa ơi, trong hình có những món nào vậy?", "LIST"),
        ("Kể xem trong ảnh có những loại đồ vật nào nha?", "LIST"),
        ("Trong hình có những vật thể nào?", "LIST"),
        ("Kể xem có những món đồ gì trong ảnh nha?", "LIST"),
        ("Cái hộp nằm bên nào trong hình vậy?", "LOCATION"),
        ("Ê, chai nước ở phía nào của ảnh thế?", "LOCATION"),
        ("Đùa ơi, mô hình YOLO hoạt động thế nào?", "OUT_OF_SCOPE"),
        ("Bạn ơi, pin điện thoại còn bao nhiêu phần trăm?", "OUT_OF_SCOPE"),
    ]
    for idx, (question, intent) in enumerate(synthetic):
        group = f"synthetic::{template_key(question)}"
        rows.append({"question_id": f"{group}__{idx}", "source_id": group,
                     "variant": "intent_paraphrase", "question": question, "intent": intent})
    # Generate diverse surface forms for the same generic count intent. These
    # are supervised examples, not inference-time phrase rules.
    prefixes = ["", "Ê, ", "Ủa, ", "Đùa ơi, ", "Bạn ơi, ", "Nè, ", "Cho mình hỏi, ", "Trời ơi, "]
    nouns = ["vật", "vật thể", "đồ vật", "đối tượng", "món đồ", "thứ", "đồ"]
    scenes = ["ảnh", "hình", "bức ảnh", "khung hình", "bức hình"]
    suffixes = ["?", " vậy?", " vậy nhỉ?", " nha?", " thế?"]
    candidates = set()
    for prefix in prefixes:
        for noun in nouns:
            for scene in scenes:
                for suffix in suffixes:
                    candidates.add(f"{prefix}đoán xem được nhiêu {noun} trong {scene}{suffix}")
                    candidates.add(f"{prefix}trong {scene} có mấy {noun}{suffix}")
                    candidates.add(f"{prefix}có bao nhiêu {noun} trong {scene}{suffix}")
                    candidates.add(f"{prefix}đếm giúp mình số {noun} trong {scene}{suffix}")
            for suffix in suffixes:
                candidates.add(f"{prefix}tổng cộng có nhiêu {noun}{suffix}")
                candidates.add(f"{prefix}đoán xem có mấy {noun}{suffix}")
    selected = sorted(random.Random(420).sample(sorted(candidates), 256))
    for idx, question in enumerate(selected):
        group = f"synthetic_count_all::{idx:04d}"
        rows.append({"question_id": f"{group}__0", "source_id": group,
                     "variant": "intent_paraphrase", "question": question, "intent": "COUNT"})
    list_candidates = set()
    list_nouns = ["vật thể", "đồ vật", "món đồ", "đối tượng"]
    for prefix in prefixes:
        for noun in list_nouns:
            for scene in scenes:
                for suffix in suffixes:
                    list_candidates.add(f"{prefix}kể xem trong {scene} có những {noun} nào{suffix}")
                    list_candidates.add(f"{prefix}trong {scene} có những {noun} nào{suffix}")
                    list_candidates.add(f"{prefix}liệt kê giúp mình các {noun} trong {scene}{suffix}")
                    list_candidates.add(f"{prefix}những loại {noun} nào xuất hiện trong {scene}{suffix}")
                    list_candidates.add(f"{prefix}có những gì trong {scene}{suffix}")
    selected_list = sorted(random.Random(421).sample(sorted(list_candidates), 128))
    for idx, question in enumerate(selected_list):
        group = f"synthetic_list_all::{idx:04d}"
        rows.append({"question_id": f"{group}__0", "source_id": group,
                     "variant": "intent_paraphrase", "question": question, "intent": "LIST"})
    return pd.DataFrame(rows)


def build_accented_test(test_csv: Path) -> pd.DataFrame:
    test = pd.read_csv(test_csv).dropna(subset=["question"]).copy()
    test["question"] = test.question.map(restore_accents)
    return test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/intent_train.csv")
    parser.add_argument("--test", default="data/intent_test.csv")
    parser.add_argument("--output-dir", default="data/intent_slm_v4")
    args = parser.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    augmented = build_augmented_train(Path(args.train))
    accented_test = build_accented_test(Path(args.test))
    train_path, test_path = out / "intent_train_augmented.csv", out / "intent_test_diacritized.csv"
    augmented.to_csv(train_path, index=False, encoding="utf-8-sig")
    accented_test.to_csv(test_path, index=False, encoding="utf-8-sig")
    print(f"Train: {len(augmented):,} rows from {augmented.source_id.nunique():,} source questions")
    print(f"Test: {len(accented_test):,} accent-restored questions (not used in training)")
    print("Saved:", train_path, test_path)


if __name__ == "__main__":
    main()
