"""Chuyển checkpoint PyTorch IntentSLMQA-v2 (best_v2_compatible.pt) sang TFLite INT8 cho TFLite Micro.

Checkpoint không kèm mã forward; kiến trúc dưới đây dựng lại từ shape trọng số và đã kiểm chứng trên
intent_train.csv (đúng 100%, loss thấp nhất trong các biến thể thử: pooling, padding conv, mã hóa byte, thứ tự norm).

Kiến trúc (đã dò):
  word ids [WL]  -> Embedding 512x96 -> Conv1D k=2,3,4,5 (64 kênh, valid) -> ReLU -> max toàn chuỗi (không mask)
  byte ids [BL]  -> Embedding 258x16 -> Conv1D k=3,4,5   (24 kênh, valid) -> ReLU -> max toàn chuỗi
  concat 328 -> Dense 145 -> ReLU -> LayerNorm(eps 1e-5) -> 3 head: scope(2) | operation(4) | target(9)
Tiền xử lý (ngoài mô hình, firmware phải làm giống hệt):
  - câu -> common.normalize (bỏ dấu, chữ thường, chỉ a-z0-9, gộp khoảng trắng)
  - từ: cụm tên vật (common.find_objects) thay bằng "<lớp>_obj"; tra word_vocab, không có -> 1 (<unk>); pad 0
  - byte: UTF-8 của câu đã normalize, id = byte + 2; pad 0
Giải mã output (1 tensor 15 giá trị, int8):
  [0:2] scope: argmax == 0 -> OUT_OF_SCOPE; ngược lại intent = ["COUNT","EXIST","LIST","LOCATION"][argmax [2:6]]
  [6:15] target: ["bottle".."toy_car","ALL","UNSPECIFIED"] (dùng cho chung kết)

Chạy (cần torch + tensorflow, ví dụ .venv-torch):
  python pipeline/intent/convert_slmqa.py --ckpt best_v2_compatible.pt --out runs/intent_slmqa_v2
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import numpy as np
import pandas as pd
import torch
import tensorflow as tf
import keras
from keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import normalize, find_objects, INTENTS, run_meta
from intent.train_intent import GatherEmbedding

OPS = ["COUNT", "EXIST", "LIST", "LOCATION"]


# ---------------------------------------------------------------- tiền xử lý
def word_tokens(question):
    t = normalize(question).split()
    out, last = [], 0
    for s, e, cls in find_objects(t):
        out += t[last:s] + [f"{cls}_obj"]
        last = e
    return out + t[last:]


def encode(question, vocab, wl, bl):
    w = [vocab.get(x, 1) for x in word_tokens(question)][:wl]
    b = [min(c + 2, 257) for c in normalize(question).encode("utf-8")][:bl]
    return (np.array(w + [0] * (wl - len(w)), np.int32), np.array(b + [0] * (bl - len(b)), np.int32))


def encode_all(questions, vocab, wl, bl):
    pairs = [encode(q, vocab, wl, bl) for q in questions]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])


def decode(out15):
    """out15: [N,15] (float hoặc đã dequant) -> (intent, target_idx)."""
    op = np.asarray(OPS)[out15[:, 2:6].argmax(1)]
    intent = np.where(out15[:, 0:2].argmax(1) == 0, "OUT_OF_SCOPE", op)
    return intent, out15[:, 6:15].argmax(1)


# ---------------------------------------------------------------- mô hình
@keras.saving.register_keras_serializable()
class PlainLayerNorm(layers.Layer):
    """LayerNorm KHÔNG affine, viết bằng MEAN/SUB/MUL/ADD/RSQRT (đều có kernel INT8 trên TFLite Micro).
    LayerNormalization của Keras khi convert sinh DEQUANTIZE -> NEG(float) -> QUANTIZE: không full-int8.
    gamma/beta được gộp vào Dense head phía sau (chính xác về toán)."""
    def __init__(self, eps=1e-5, **kw):
        super().__init__(**kw)
        self.eps = eps

    def call(self, x):
        c = x - tf.reduce_mean(x, axis=-1, keepdims=True)
        v = tf.reduce_mean(c * c, axis=-1, keepdims=True)
        return c * tf.math.rsqrt(v + self.eps)

    def get_config(self):
        return {**super().get_config(), "eps": self.eps}


def build_keras(sd, wl, bl):
    wid = layers.Input((wl,), dtype="int32", name="word_ids")
    bid = layers.Input((bl,), dtype="int32", name="byte_ids")
    we = GatherEmbedding(*sd["word_embedding.weight"].shape, name="word_emb")(wid)
    be = GatherEmbedding(*sd["byte_embedding.weight"].shape, name="byte_emb")(bid)
    feats = []
    for pre, e, n in (("word_convs", we, 4), ("byte_convs", be, 3)):
        for i in range(n):
            out_ch, _, k = sd[f"{pre}.{i}.weight"].shape
            c = layers.Conv1D(out_ch, k, activation="relu", name=f"{pre}_{i}")(e)
            feats.append(layers.GlobalMaxPooling1D()(c))
    h = layers.Concatenate()(feats)
    h = layers.Dense(sd["fusion.weight"].shape[0], activation="relu", name="fusion")(h)
    h = PlainLayerNorm(1e-5, name="norm")(h)
    out = layers.Dense(15, name="heads")(h)          # scope | operation | target gộp 1 tensor, đã gộp gamma/beta
    m = keras.Model([wid, bid], out, name="intent_slmqa_v2")

    t = {k: v.numpy() for k, v in sd.items()}
    m.get_layer("word_emb").set_weights([t["word_embedding.weight"]])
    m.get_layer("byte_emb").set_weights([t["byte_embedding.weight"]])
    for pre, n in (("word_convs", 4), ("byte_convs", 3)):
        for i in range(n):   # torch (out,in,k) -> keras (k,in,out)
            m.get_layer(f"{pre}_{i}").set_weights([t[f"{pre}.{i}.weight"].transpose(2, 1, 0), t[f"{pre}.{i}.bias"]])
    m.get_layer("fusion").set_weights([t["fusion.weight"].T, t["fusion.bias"]])
    hw = np.concatenate([t["scope_head.weight"], t["operation_head.weight"], t["target_head.weight"]], 0)  # (15,145)
    hb = np.concatenate([t["scope_head.bias"], t["operation_head.bias"], t["target_head.bias"]], 0)
    g, b = t["norm.weight"], t["norm.bias"]           # W(g*z + b) + c = (W*g) z + (W b + c)
    m.get_layer("heads").set_weights([(hw * g[None]).T, hw @ b + hb])
    return m


def torch_ref(sd, W, B):
    """Forward tham chiếu bằng PyTorch (đúng biến thể đã dò)."""
    F = torch.nn.functional
    W, B = torch.from_numpy(W).long(), torch.from_numpy(B).long()
    we = F.embedding(W, sd["word_embedding.weight"]).transpose(1, 2)
    be = F.embedding(B, sd["byte_embedding.weight"]).transpose(1, 2)
    f = [F.relu(F.conv1d(we, sd[f"word_convs.{i}.weight"], sd[f"word_convs.{i}.bias"])).amax(-1) for i in range(4)]
    f += [F.relu(F.conv1d(be, sd[f"byte_convs.{i}.weight"], sd[f"byte_convs.{i}.bias"])).amax(-1) for i in range(3)]
    h = F.relu(F.linear(torch.cat(f, 1), sd["fusion.weight"], sd["fusion.bias"]))
    h = F.layer_norm(h, (h.shape[1],), sd["norm.weight"], sd["norm.bias"], eps=1e-5)
    return torch.cat([F.linear(h, sd[f"{n}_head.weight"], sd[f"{n}_head.bias"])
                      for n in ("scope", "operation", "target")], 1).numpy()


# ---------------------------------------------------------------- TFLite
def export_int8(m, W, B, n_rep=None, seed=42):   # None = toàn bộ train
    idx = np.random.default_rng(seed).permutation(len(W))[:n_rep]

    def rep():
        for i in idx:
            yield {"word_ids": W[i:i + 1], "byte_ids": B[i:i + 1]}   # theo tên: thứ tự input TFLite có thể đảo
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_run(tfl, W, B):
    it = tf.lite.Interpreter(model_content=tfl,   # tắt XNNPACK: chạy đúng kernel builtin, danh sách op thật
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    ins ={d["name"]: d for d in it.get_input_details()}
    iw = next(d for n, d in ins.items() if "word" in n)
    ib = next(d for n, d in ins.items() if "byte" in n)
    od = it.get_output_details()[0]
    sc, zp = od["quantization"]
    outs = []
    for w, b in zip(W, B):
        it.set_tensor(iw["index"], w[None].astype(iw["dtype"]))
        it.set_tensor(ib["index"], b[None].astype(ib["dtype"]))
        it.invoke()
        q = it.get_tensor(od["index"])[0].astype(np.float32)
        outs.append((q - zp) * sc if sc else q)
    ops = sorted({d["op_name"] for d in it._get_ops_details()})
    io = {"inputs": [(d["name"], d["shape"].tolist(), d["dtype"].__name__) for d in it.get_input_details()],
          "output": (od["name"], od["shape"].tolist(), od["dtype"].__name__, [float(sc), int(zp)])}
    return np.stack(outs), ops, io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best_v2_compatible.pt")
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default="runs/intent_slmqa_v2")
    ap.add_argument("--wl", type=int, default=32, help="số từ tối đa (train/test dài nhất 21)")
    ap.add_argument("--bl", type=int, default=128, help="số byte tối đa (train/test dài nhất 85)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    assert ck["architecture"] == "IntentSLMQA-v2", ck["architecture"]
    sd, vocab = ck["model"], ck["word_vocab"]
    assert ck["intent_names"] == INTENTS

    tr = pd.read_csv(Path(a.data) / "intent_train.csv")
    te = pd.read_csv(Path(a.data) / "intent_test.csv")
    Wtr, Btr = encode_all(tr["question"], vocab, a.wl, a.bl)
    Wte, Bte = encode_all(te["question"], vocab, a.wl, a.bl)

    m = build_keras(sd, a.wl, a.bl)
    n_params = int(m.count_params())
    ref_tr, ref_te = torch_ref(sd, Wtr, Btr), torch_ref(sd, Wte, Bte)
    k_tr = m.predict([Wtr, Btr], verbose=0)
    print(f"tham số Keras={n_params:,} (checkpoint ghi {ck.get('params')}); "
          f"lệch max torch-keras = {np.abs(k_tr - ref_tr).max():.2e}")

    tfl = export_int8(m, Wtr, Btr)
    path = out / "intent_slmqa_v2_int8.tflite"
    path.write_bytes(tfl)
    q_tr, ops, io = tflite_run(tfl, Wtr, Btr)
    q_te, _, _ = tflite_run(tfl, Wte, Bte)

    y = tr["intent"].values
    i_ref_tr, _ = decode(ref_tr)
    i_q_tr, _ = decode(q_tr)
    i_ref_te, t_ref_te = decode(ref_te)
    i_q_te, t_q_te = decode(q_te)
    summ = {
        "ckpt": a.ckpt, "params": n_params, "tflite_bytes": len(tfl), "ops": ops, "io": io,
        "wl": a.wl, "bl": a.bl,
        "train_acc_torch": float((i_ref_tr == y).mean()),
        "train_acc_int8": float((i_q_tr == y).mean()),
        "test_agree_int8_vs_torch": float((i_q_te == i_ref_te).mean()),
        "test_target_agree_int8_vs_torch": float((t_q_te == t_ref_te).mean()),
        "test_pred_dist_int8": pd.Series(i_q_te).value_counts().to_dict(),
        "decode": {"scope_oos_index": 0, "operations": OPS, "targets": ck["target_names"],
                   "slices": {"scope": [0, 2], "operation": [2, 6], "target": [6, 15]}},
        "preprocess": "normalize -> thay cụm tên vật bằng <lớp>_obj -> word_vocab (unk=1, pad=0); "
                      "byte = utf8(normalize(câu)) + 2 (pad=0)",
        "meta": run_meta(),
    }
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(vocab, open(out / "word_vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    pd.DataFrame({"question_id": te["question_id"], "intent": i_q_te}).to_csv(out / "intent_test_pred_int8.csv",
                                                                             index=False)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("meta", "decode", "preprocess")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
