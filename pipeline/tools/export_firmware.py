"""Sinh file model cho firmware ESP32-S3 (edge-ai-challenge-2026-baseline/main/models/).

  det_model.cc/.h      mảng C của detection .tflite (alignas 16)
  textcnn_model.cc/.h  mảng C của intent .tflite (IntentSLMQA-v2, 2 input word/byte, 1 output 15)
  vocab.cc/.h          word vocab (vocab[k] = id k+2), bảng cụm tên vật -> lớp (khớp common.OBJECT_SYNONYMS),
                       hằng số decode detection (DET_BASE_K) lấy từ summary.json cạnh file detection

Chạy (từ thư mục EdgeAI):
  python pipeline/tools/export_firmware.py --det runs/v14_real/det_int8.tflite \
      --intent runs/intent_slmqa_v2/intent_slmqa_v2_int8.tflite --out edge-ai-challenge-2026-baseline/main/models
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OBJECT_SYNONYMS

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def c_array(name, data):
    rows = [", ".join(f"0x{b:02x}" for b in data[i:i + 16]) for i in range(0, len(data), 16)]
    body = ",\n  ".join(rows)
    return (f'#include "{name}.h"\n/* sinh boi pipeline/tools/export_firmware.py - khong sua tay */\n'
            f"alignas(16) const unsigned char {name}[] = {{\n  {body}\n}};\n"
            f"const unsigned int {name}_len = {len(data)};\n")


def c_header(name):
    return f"#pragma once\nextern const unsigned char {name}[];\nextern const unsigned int {name}_len;\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--intent", required=True)
    ap.add_argument("--vocab", help="mặc định word_vocab.json cạnh file intent")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    det, txt = Path(a.det), Path(a.intent)

    for name, src in (("det_model", det), ("textcnn_model", txt)):
        (out / f"{name}.cc").write_text(c_array(name, src.read_bytes()), encoding="ascii")
        (out / f"{name}.h").write_text(c_header(name), encoding="ascii")

    det_sum = json.loads((det.parent / "summary.json").read_text(encoding="utf-8"))
    assert det_sum["imgsz"] == "320x240" and det_sum["strides"] == "4,8,16", det_sum["imgsz"]
    det_k = float(det_sum["det_k"])
    thr_file = det.parent / "class_thresh.json"            # pipeline/det/tune_class_thresh.py; khong co -> 0.35 moi lop
    thr = json.loads(thr_file.read_text(encoding="utf-8"))["thresholds"] if thr_file.exists() else {}
    thr = [float(thr.get(c, 0.35)) for c in CLASSES]

    vocab = json.loads(Path(a.vocab or txt.parent / "word_vocab.json").read_text(encoding="utf-8"))
    inv = sorted(vocab.items(), key=lambda kv: kv[1])
    assert [i for _, i in inv] == list(range(len(inv))) and inv[0][0] == "<pad>" and inv[1][0] == "<unk>"
    words = [w for w, _ in inv[2:] if not w.startswith("<extra_")]      # <extra_*> nằm cuối, không bao giờ khớp
    assert all(not w.startswith("<") for w in words)
    assert [vocab[w] for w in words] == list(range(2, 2 + len(words)))

    phrases = sorted(((n, CLASSES.index(c)) for c, ns in OBJECT_SYNONYMS.items() for n in ns),
                     key=lambda p: -len(p[0].split()))        # như common._phrase_table: nhiều từ trước (sort ổn định)
    for c in CLASSES:
        assert f"{c}_obj" in vocab, c

    q = lambda s: '"' + s + '"'
    cc = ['#include "vocab.h"', "/* sinh boi pipeline/tools/export_firmware.py - khong sua tay */",
          "const char *const vocab[] = {", *[f"  {q(w)}," for w in words], "};",
          f"const int vocab_len = {len(words)};", "",
          "/* cum ten vat (common.OBJECT_SYNONYMS), nhieu tu truoc -> thay bang <lop>_obj */",
          "const char *const obj_phrases[] = {", *[f"  {q(p)}," for p, _ in phrases], "};",
          "const signed char obj_phrase_cls[] = {" + ", ".join(str(c) for _, c in phrases) + "};",
          f"const int obj_phrase_len = {len(phrases)};", ""]
    (out / "vocab.cc").write_text("\n".join(cc), encoding="ascii")
    (out / "vocab.h").write_text(
        "#pragma once\n/* sinh boi pipeline/tools/export_firmware.py */\n"
        f"#define DET_BASE_K {det_k:.4f}f   /* base box = 2.5 * stride * DET_BASE_K (det_k trong summary.json) */\n"
        f"/* nguong score rieng tung lop {' '.join(CLASSES)} (class_thresh.json canh file detection) */\n"
        f"#define DET_CLASS_THRESH {{{', '.join(f'{t:.3f}f' for t in thr)}}}\n"
        "extern const char *const vocab[];\nextern const int vocab_len;\n"
        "extern const char *const obj_phrases[];\nextern const signed char obj_phrase_cls[];\n"
        "extern const int obj_phrase_len;\n", encoding="ascii")
    print(f"det {det.stat().st_size} B, intent {txt.stat().st_size} B, vocab {len(words)} tu, "
          f"{len(phrases)} cum ten vat, DET_BASE_K={det_k}, nguong lop {thr} -> {out}")


if __name__ == "__main__":
    main()
