"""So khớp luật intent C của firmware (logic.c: intent_rewrite, intent_oos_rule) với pipeline/intent/rules.py.

Câu thử: intent_train.csv + các file --extra (cột question) + biến thể teencode sinh ngẫu nhiên (thay từ bằng viết
tắt trong bảng TEEN, kéo dài chữ cái). Tất cả qua browser_strip (như web) trước khi đưa vào C / Python.
Chạy (từ thư mục EdgeAI, cần gcc):
  python pipeline/tools/check_intent_rules.py --fw edge-ai-challenge-2026-baseline
"""
import argparse, random, subprocess, sys, tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import normalize
from intent import rules
from tools.check_firmware_host import browser_strip


def teen_variants(questions, n, seed=0):
    rng = random.Random(seed)
    inv = {}
    for src, dst in rules.TEEN.items():
        inv.setdefault(dst, []).append(src)
    inv.setdefault("bao nhieu", []).append("bn")
    inv.setdefault("ban", []).append("bn")
    out = []
    for q in rng.sample(questions, min(n, len(questions))):
        t = " " + normalize(browser_strip(q)) + " "
        for dst, srcs in inv.items():
            if f" {dst} " in t and rng.random() < 0.7:
                t = t.replace(f" {dst} ", f" {rng.choice(srcs)} ", 1)
        toks = t.split()
        if toks and rng.random() < 0.5:                     # kéo dài 1 chữ cái: "nao" -> "naooo"
            i = rng.randrange(len(toks))
            if toks[i] and toks[i][-1].isalpha():
                toks[i] += toks[i][-1] * rng.randint(2, 4)
        out.append(" ".join(toks))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", default="edge-ai-challenge-2026-baseline")
    ap.add_argument("--data", default=".")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--n-teen", type=int, default=3000)
    a = ap.parse_args()
    fw = Path(a.fw)
    qs = pd.read_csv(Path(a.data) / "intent_train.csv").question.tolist()
    for f in a.extra:
        qs += pd.read_csv(f).question.tolist()
    lines = [browser_strip(q) for q in qs] + teen_variants(qs, a.n_teen)
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "rules_host.exe"
        cmd = ["gcc", "-O2", "-Wall", f"-I{fw}/main", f"-I{fw}/main/models", f"{fw}/test/rules_host.c",
               f"{fw}/main/logic.c", "-x", "c", f"{fw}/main/models/vocab.cc", "-lm", "-o", str(exe)]
        subprocess.run(cmd, check=True)
        res = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    got = [l.split("\t") for l in res.stdout.splitlines()]
    assert len(got) == len(lines), (len(got), len(lines))
    bad = 0
    for line, (c_text, c_rule) in zip(lines, got):
        p_text = rules.rewrite(normalize(line)); p_rule = rules.oos_rule(p_text)
        if c_text != p_text or int(c_rule) != p_rule:
            bad += 1
            if bad <= 10:
                print(f"  LECH: '{line}'\n     C : '{c_text}' luat {c_rule}\n     Py: '{p_text}' luat {p_rule}")
    n_rule = sum(int(r) > 0 for _, r in got)
    print(f"{len(lines)} cau ({len(qs)} cau goc + {len(lines) - len(qs)} bien the teencode): lech C/Python {bad}, "
          f"cau bi luat ep OOS {n_rule}")
    print("OK" if bad == 0 else "LOI")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
