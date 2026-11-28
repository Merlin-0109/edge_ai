"""Sinh bảng luật intent cho firmware từ pipeline/intent/rules.py (nguồn duy nhất).

Chạy (từ thư mục EdgeAI):
  python pipeline/tools/export_intent_rules.py --out edge-ai-challenge-2026-baseline/main/models/intent_rules.h
Bảng vật trong 7 lớp không sinh ở đây: firmware dùng obj_phrases (vocab.cc, cùng nguồn common.OBJECT_SYNONYMS).
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intent import rules


def c_strs(name, items):
    body = "\n".join(f'    "{s}",' for s in items)
    return f"static const char *const {name}[] = {{\n{body}\n}};\n#define {name}_N {len(items)}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for s in [*rules.TEEN, *rules.TEEN.values(), *rules.BN_BAN_NEXT, *rules.BN_BAN_PREV, *rules.ATTR, *rules.OUT_OBJ]:
        assert all(c.islower() or c.isdigit() or c == " " for c in s) and s.isascii(), s
    teen = sorted(rules.TEEN.items())
    text = ("#pragma once\n/* sinh boi pipeline/tools/export_intent_rules.py tu pipeline/intent/rules.py - khong sua tay.\n"
            " * Chi include trong logic.c. Thuat toan: intent_rewrite / intent_oos_rule (logic.c). */\n\n"
            + c_strs("TEEN_SRC", [k for k, _ in teen]) + c_strs("TEEN_DST", [v for _, v in teen])
            + f'#define BN_TOKEN "{rules.BN}"\n' + c_strs("BN_BAN_NEXT", rules.BN_BAN_NEXT)
            + c_strs("BN_BAN_PREV", rules.BN_BAN_PREV)
            + c_strs("ATTR_PHRASES", rules.ATTR) + c_strs("OUT_OBJ_PHRASES", rules.OUT_OBJ))
    Path(a.out).write_text(text, encoding="ascii")
    print(f"teencode {len(teen)}, thuoc tinh {len(rules.ATTR)}, vat ngoai 7 lop {len(rules.OUT_OBJ)} -> {a.out}")


if __name__ == "__main__":
    main()
