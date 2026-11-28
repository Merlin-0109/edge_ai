"""Kiểm tra logic C của firmware trên máy host, so với Python (không cần ESP32).

  1. Intent: 6000 câu intent_train.csv bỏ dấu kiểu trình duyệt -> C normalize + encode, so với
     intent/convert_slmqa.encode (word id và byte id phải trùng 100%).
  2. Detection: N ảnh train -> TFLite INT8 v14 -> dump output int8 -> C decode_levels, so với
     det/post.decode + ngưỡng riêng từng lớp (class_thresh.json), iou 0.5, tối đa 20 box, mỗi ô một nhãn.

Chạy (từ thư mục EdgeAI, cần gcc + .venv-torch):
  set EDGE_IMGSZ=320x240 & set EDGE_STRIDES=4,8,16
  python pipeline/tools/check_firmware_host.py --fw edge-ai-challenge-2026-baseline --n-img 200
"""
import argparse, json, os, re, struct, subprocess, sys, tempfile, unicodedata
from pathlib import Path

os.environ.setdefault("EDGE_IMGSZ", "320x240")
os.environ.setdefault("EDGE_STRIDES", "4,8,16")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def browser_strip(q):
    """Như index.html: NFD, bỏ dấu kết hợp, đ->d, ký tự ngoài ASCII in được -> ' '."""
    q = unicodedata.normalize("NFD", q)
    q = re.sub("[̀-ͯ]", "", q).replace("đ", "d").replace("Đ", "D")
    return re.sub(r"[^\x20-\x7e]", " ", q)[:500]


def build(fw, tmp):
    exe = Path(tmp) / "host_compare.exe"
    cmd = ["gcc", "-O2", "-Wall", f"-I{fw}/main", f"-I{fw}/main/models", f"{fw}/test/host_compare.c",
           f"{fw}/main/logic.c", "-x", "c", f"{fw}/main/models/vocab.cc", "-lm", "-o", str(exe)]
    subprocess.run(cmd, check=True)
    return exe


def check_intent(exe, data, tmp, vocab):
    from intent.convert_slmqa import encode
    df = pd.read_csv(Path(data) / "intent_train.csv")
    qs = [browser_strip(q) for q in df["question"]]
    txt = Path(tmp) / "q.txt"
    txt.write_text("\n".join(qs) + "\n", encoding="ascii")
    out = subprocess.run([str(exe), "intent", str(txt)], capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == len(df), (len(out), len(df))
    bad = 0
    for q, line in zip(df["question"], out):
        w, b = line.split("|")
        cw, cb = np.array(w.split(), int), np.array(b.split(), int)
        pw, pb = encode(q, vocab, 32, 128)
        if not (np.array_equal(cw, pw) and np.array_equal(cb, pb)):
            bad += 1
            if bad <= 5:
                print("  LECH:", q, "\n   C ", cw[:12], "\n   py", pw[:12])
    print(f"intent: {len(df) - bad}/{len(df)} câu mã hóa trùng Python")
    return bad == 0


def check_det(exe, data, tmp, det_path, n_img, thr):
    """thr: 7 ngưỡng theo lớp. Python: decode ở ngưỡng nhỏ nhất -> lọc theo lớp -> 20 box điểm cao nhất."""
    from det.tune_class_thresh import apply
    import cv2
    from tflite_utils import TFLiteRunner
    from det.post import decode
    run = TFLiteRunner(str(det_path))
    it = run.it
    outs = sorted(it.get_output_details(), key=lambda d: -int(np.prod(d["shape"])))
    imgs = sorted((Path(data) / "train" / "images").glob("*"))[:n_img]
    dump = Path(tmp) / "det.bin"
    refs = []
    with open(dump, "wb") as f:
        f.write(struct.pack("<i", len(imgs)))
        for p in imgs:
            im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            assert im.shape == (240, 320, 3), im.shape
            deq = run(im.astype(np.float32) / 255.0)
            refs.append(apply(decode(deq, conf=min(thr), iou=0.5, max_det=300, multi_label=False), thr))
            for d in outs:
                q = it.get_tensor(d["index"])[0]
                sc, zp = d["quantization"]
                f.write(struct.pack("<iiif", q.shape[0], q.shape[1], zp, sc))
                f.write(q.astype(np.int8).tobytes())
    lines = subprocess.run([str(exe), "det", str(dump), *map(str, thr)], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    k, bad, max_err, nbox, ties = 0, 0, 0.0, 0, 0
    for r in refs:
        n = int(lines[k].split()[1]); k += 1
        c = np.array([[float(x) for x in lines[k + i].split()] for i in range(n)]).reshape(-1, 6); k += n
        nbox += len(r)
        r = r[:, [5, 4, 0, 1, 2, 3]]                    # -> cls score x1 y1 x2 y2 như C
        key = lambda a: np.lexsort((a[:, 2], a[:, 0], -np.round(a[:, 1], 4)))   # box bằng score: thứ tự tùy ý
        c, r = c[key(c)], r[key(r)]
        if n != len(r) or not np.array_equal(c[:, 0].astype(int), r[:, 0].astype(int)):
            bad += 1
            continue
        for row in c:                                   # mỗi box C ghép với box Python cùng lớp gần nhất
            same = r[r[:, 0] == row[0]]
            err = np.abs(same[:, 1:6] - row[1:6]).max(1)
            if err.min() > 0.01 and np.abs(same[:, 1] - row[1]).min() < 1e-5:
                ties += 1                               # cùng score (2 ô cùng giá trị int8): NMS giữ ô nào là tùy
            else:
                max_err = max(max_err, err.min())
    print(f"det: {len(refs) - bad}/{len(refs)} ảnh trùng số box + lớp với post.decode ({nbox} box), "
          f"lệch tọa độ/score lớn nhất {max_err:.4f}; {ties} box hòa điểm (chọn ô khác Python, cùng score)")
    return bad == 0 and max_err < 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", default="edge-ai-challenge-2026-baseline")
    ap.add_argument("--data", default=".")
    ap.add_argument("--det", default="runs/v14_real/det_int8.tflite")
    ap.add_argument("--vocab", default="runs/intent_slmqa_v2/word_vocab.json")
    ap.add_argument("--n-img", type=int, default=200)
    ap.add_argument("--thr", default="runs/v14_real/class_thresh.json", help="ngưỡng theo lớp; không có file -> 0.35")
    a = ap.parse_args()
    vocab = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(a.fw, tmp)
        ok = check_intent(exe, a.data, tmp, vocab)
        names = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
        t = json.loads(Path(a.thr).read_text(encoding="utf-8"))["thresholds"] if Path(a.thr).exists() else {}
        thr = [float(t.get(n, 0.35)) for n in names]
        print("ngưỡng theo lớp:", dict(zip(names, thr)))
        ok &= check_det(exe, a.data, tmp, a.det, a.n_img, thr)
    print("OK" if ok else "CO LECH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
