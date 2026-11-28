"""Luật bổ sung quanh model intent (chạy trên câu đã bỏ dấu, như firmware nhận từ web).

  1. TRƯỚC model, viết lại teencode / viết tắt về dạng chuẩn (`rewrite`): "bn" -> "bao nhieu" (hoặc "ban" khi
     là đại từ), "dt" -> "dien thoai", "ko" -> "khong", "j" -> "gi"...; gộp chữ lặp >= 3 lần ("naooo" -> "nao").
  2. SAU model, ép OUT_OF_SCOPE (`oos_rule`) khi câu:
       - hỏi THUỘC TÍNH của vật (màu, giá, hãng, nặng, pin, số trang, chất liệu, tên...), hoặc
       - nhắc vật NGOÀI 7 lớp BTC và không nhắc vật nào trong 7 lớp.
     Luật chỉ chuyển sang OUT_OF_SCOPE, không bao giờ biến câu ngoài phạm vi thành trong phạm vi;
     intent trong phạm vi (COUNT/EXIST/LIST/LOCATION) và đối tượng vẫn do model quyết định.

Bảng ở đây là NGUỒN DUY NHẤT: pipeline/tools/export_intent_rules.py sinh main/models/intent_rules.h cho firmware,
logic C (intent_rewrite, intent_oos_rule trong logic.c) làm đúng thuật toán dưới đây (so khớp bằng
pipeline/tools/check_intent_rules.py). Đã kiểm tra trên intent_train.csv: luật không bắn nhầm câu trong phạm vi nào.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OBJECT_SYNONYMS, OUT_OBJECTS

# --- 1. teencode / viết tắt: 1 từ -> cụm chuẩn (so khớp nguyên từ, sau khi bỏ dấu + chữ thường)
# Chỉ viết lại về từ CÓ trong câu trong phạm vi của intent_train.csv. Không viết lại về "gi", "em", "a", "lam"
# (trong train BTC chỉ gặp ở câu OUT_OF_SCOPE -> kéo model về OOS, vd "dem ho e may cuon sach" -> OOS),
# "voi" (chỉ có trong "so voi" của LOCATION), "phai" (trùng "ben phai"), từ ngoài vocab (cung, roi...).
TEEN = {
    "ko": "khong", "k": "khong", "kh": "khong", "khg": "khong", "kg": "khong", "hok": "khong", "hong": "khong",
    "hem": "khong", "hk": "khong", "khum": "khong", "hum": "khong", "khom": "khong",
    "z": "vay", "v": "vay", "zay": "vay", "dzay": "vay", "dza": "vay", "za": "vay",
    "dc": "duoc", "dk": "duoc", "dcc": "duoc",
    "mik": "minh", "mk": "minh", "mjk": "minh", "mh": "minh",
    "nc": "nuoc",
    "dt": "dien thoai", "dth": "dien thoai", "dthoai": "dien thoai", "dienthoai": "dien thoai",
    "dtdd": "dien thoai", "iphone": "dien thoai",
    "bnhiu": "bao nhieu", "bnhieu": "bao nhieu", "bnh": "bao nhieu", "baonhieu": "bao nhieu", "nhiu": "nhieu",
    "trog": "trong", "trg": "trong", "trng": "trong", "hih": "hinh", "hjnh": "hinh", "hnh": "hinh",
    "bt": "biet", "bik": "biet", "bjk": "biet",
}
# "bn": là "ban" khi đứng trước các từ BN_BAN_NEXT (bạn ơi, bạn có...), sau BN_BAN_PREV (trên bàn, mặt bàn)
# hoặc cuối câu; còn lại là "bao nhieu"
BN = "bn"
BN_BAN_NEXT = ["oi", "co", "xem", "thay", "biet", "giup", "cho", "dem", "liet", "nhin", "tim", "ke", "noi", "hay"]
BN_BAN_PREV = ["tren", "mat", "duoi", "canh"]

# --- 2a. hỏi thuộc tính của vật -> OUT_OF_SCOPE (cụm, so khớp nguyên từ)
ATTR = [
    "mau gi", "mau nao", "mau sac", "mau la", "co mau",
    "gia bao nhieu", "gia tien", "bao nhieu tien", "gia ca", "may tien", "bao tien", "het bao nhieu",
    "hang nao", "hang gi", "thuong hieu", "nhan hieu",
    "nang bao nhieu", "nang khong", "nang may", "bao nhieu kg", "bao nhieu ky", "bao nhieu ki", "bao nhieu gam",
    "can nang", "khoi luong",
    "pin", "bao nhieu trang", "may trang",
    "lam bang", "chat lieu", "bang nhua", "bang su", "bang go", "bang kim loai",
    "ten la gi", "ten gi", "ten cua",
    "dung de", "cong dung", "de lam gi",
    "kich thuoc", "kich co", "dai bao nhieu", "cao bao nhieu", "rong bao nhieu", "to hay nho", "lon hay nho",
    # khong dung "dat khong" / "dat hay re": bo dau thi "dat" = "dat" (dat len, EXIST) = "dat" (gia)
    "moi hay cu", "re khong", "mua o dau", "o dau mua", "mua",
    "chay bang", "chay nhanh", "co day", "khong day", "den led",
    "may gio", "cua hang", "dong cua", "mo cua",
]

# --- 2b. vật NGOÀI 7 lớp (common.OUT_OBJECTS rút từ câu OUT_OF_SCOPE của intent_train.csv + bổ sung).
# Tránh từ 1 âm tiết dễ trùng nghĩa sau khi bỏ dấu (ca/cam/cho/den/tay/the/giay/vi/hoa...): dùng cụm có loại từ.
OUT_EXTRA = [
    "but", "but bi", "but chi", "may tinh xach tay", "ipad", "tablet", "tai nghe", "loa", "dong ho",
    "kinh mat", "cai kinh", "cai vi", "chia khoa", "cai keo", "keo", "cuc tay", "cuc gom", "qua tao", "qua chuoi",
    "qua cam", "banh", "con meo", "meo", "con cho", "con chim", "chim", "con ca", "nguoi", "em be", "tre em",
    "cai ghe", "cai ban", "giuong", "tu lanh", "quat", "bong den", "den ban", "cai den", "o cam", "day sac",
    "cuc sac", "remote", "dieu khien", "cai mu", "cai non", "mu bao hiem", "doi giay", "doi dep", "cai ao",
    "cai tui", "tui xach", "balo", "cai dia", "cai bat", "cai thia", "doi dua", "cai noi", "chau cay", "cay xanh",
    "bong hoa", "binh hoa", "lo hoa", "gau bong", "bup be", "qua bong", "cay nen", "dong xu", "may anh",
    "tivi", "tv", "xe dap", "xe may", "laptop", "ban phim",
]
OUT_OBJ = sorted(set(OUT_OBJECTS) | set(OUT_EXTRA), key=lambda s: (-len(s), s))

IN_OBJ = sorted({n for names in OBJECT_SYNONYMS.values() for n in names}, key=lambda s: (-len(s), s))
RULE_NAMES = {0: "", 1: "cum tu ngoai pham vi", 2: "vat ngoai 7 lop"}


def collapse(tok):
    """Gộp chữ cái lặp >= 3 lần liên tiếp thành 1 ("naooo" -> "nao"); lặp 2 lần giữ nguyên."""
    return re.sub(r"([a-z])\1{2,}", r"\1", tok)


def rewrite(norm):
    """norm: câu đã normalize (a-z0-9, 1 khoảng trắng). Trả câu đã viết lại teencode."""
    toks = [collapse(t) for t in norm.split()]
    out = []
    for i, t in enumerate(toks):
        if t == BN:
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            prv = toks[i - 1] if i > 0 else ""
            out.append("ban" if nxt == "" or nxt in BN_BAN_NEXT or prv in BN_BAN_PREV else "bao nhieu")
        else:
            out.append(TEEN.get(t, t))
    return " ".join(out)


def _has(text, phrases):
    padded = f" {text} "
    return any(f" {p} " in padded for p in phrases)


def oos_rule(text):
    """text: câu đã rewrite. 0 = không áp luật, 1 = hỏi thuộc tính, 2 = vật ngoài 7 lớp (không có vật trong 7 lớp)."""
    if _has(text, ATTR):
        return 1
    if _has(text, OUT_OBJ) and not _has(text, IN_OBJ):
        return 2
    return 0
