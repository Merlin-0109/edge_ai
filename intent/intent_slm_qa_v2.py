"""Compact question parser and detector-grounded answerer.

The neural model predicts an intent and a target object slot. Answering is
performed from the detector's structured boxes, so the model cannot invent
counts or positions that are absent from the detector output.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset


CLASS_NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
CLASS_VI = ["chai", "cốc", "điện thoại", "sách", "chuột máy tính", "hộp", "xe đồ chơi"]
INTENT_NAMES = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
INTENT_TO_ID = {name: idx for idx, name in enumerate(INTENT_NAMES)}
TARGET_ALL = 7
TARGET_UNSPECIFIED = 8
TARGET_NAMES = CLASS_NAMES + ["ALL", "UNSPECIFIED"]

WORD_VOCAB_SIZE, WORD_DIM = 512, 96
BYTE_VOCAB_SIZE, BYTE_DIM = 258, 16
WORD_FILTERS, BYTE_FILTERS = 64, 24
FUSION_DIM, MAX_WORDS, MAX_CHARS = 145, 32, 160
MAX_PARAMS = 200_000

# Store aliases without accents; normalize_question removes Vietnamese accents.
OBJECT_ALIASES = [
    ("xe oto do choi", "toy_car"), ("o to do choi", "toy_car"),
    ("oto do choi", "toy_car"), ("xe do choi", "toy_car"),
    ("dien thoai di dong", "phone"), ("smartphone", "phone"),
    ("dien thoai", "phone"), ("phone", "phone"),
    ("chuot may tinh", "mouse"), ("chuot", "mouse"),
    ("quyen sach", "book"), ("cuon sach", "book"), ("sach", "book"),
    ("binh nuoc", "bottle"), ("chai nuoc", "bottle"),
    ("chai nhua", "bottle"), ("chai", "bottle"),
    ("coc uong nuoc", "cup"), ("coc", "cup"), ("tach", "cup"), ("ly", "cup"),
    ("thung giay", "box"), ("hop giay", "box"), ("hop", "box"),
]
OBJECT_ALIASES = sorted(OBJECT_ALIASES, key=lambda pair: len(pair[0]), reverse=True)
ALIAS_PATTERNS = [(re.compile(r"\b" + re.escape(alias) + r"\b"), name) for alias, name in OBJECT_ALIASES]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
BYTE_TO_ID = {"<pad>": 0, "<reserved>": 1}
BYTE_TO_ID.update({i: i + 2 for i in range(256)})
assert len(BYTE_TO_ID) == BYTE_VOCAB_SIZE

POLITE_PREFIXES = (
    "cho minh hoi", "cho toi hoi", "ban oi", "xin hoi", "xin cho hoi",
    "hay cho toi hoi", "hay cho minh hoi",
)
ALL_TERMS = (
    "vat the", "do vat", "loai doi tuong", "loai vat the", "loai do vat",
    "nhom doi tuong", "nhom mon do", "kieu doi tuong", "cac doi tuong",
    "tat ca doi tuong", "tong so vat the",
)


def normalize_question(text: str) -> str:
    # Preserve Vietnamese tone marks and any Unicode writing system.
    text = unicodedata.normalize("NFC", str(text).casefold())
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _fold_for_aliases(text: str) -> str:
    text = normalize_question(text).replace("đ", "d")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip()


def canonical_question(text: str) -> str:
    normalized = _fold_for_aliases(text)
    for pattern, class_name in ALIAS_PATTERNS:
        normalized = pattern.sub(f"{class_name}_obj", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def target_for_question(text: str, intent: str) -> int:
    if intent == "OUT_OF_SCOPE":
        return -100
    normalized = _fold_for_aliases(text)
    for pattern, class_name in ALIAS_PATTERNS:
        if pattern.search(normalized):
            return CLASS_TO_ID[class_name]
    if intent == "LIST" or any(term in normalized for term in ALL_TERMS):
        return TARGET_ALL
    if intent == "COUNT" and any(
        re.search(r"\b" + re.escape(term) + r"\b", normalized)
        for term in ("vat", "vat the", "do", "do vat", "doi tuong", "thu", "mon", "mon do")
    ):
        return TARGET_ALL
    return TARGET_UNSPECIFIED


def _colloquial_intent_hint(text: str):
    """Recover clear image-question operators when an informal phrasing is OOD to training."""
    q = _fold_for_aliases(text)
    image_context = any(term in q for term in (
        "anh", "hinh", "buc tranh", "khung hinh", "buc anh", "trong canh", "in the picture", "in the image"
    ))
    target = next((CLASS_TO_ID[name] for pattern, name in ALIAS_PATTERNS if pattern.search(q)), None)
    count_marker = any(term in q for term in (
        "bao nhieu", "may cai", "may chiec", "may vat", "may vat the",
        "may doi tuong", "may do vat", "may thu", "nhieu vat", "nhieu do vat",
        "nhieu doi tuong", "duoc nhieu vat", "dem", "so luong", "tong so",
    ))
    generic_object = any(re.search(r"\b" + re.escape(term) + r"\b", q) for term in (
        "vat", "vat the", "do vat", "doi tuong", "thu",
    ))
    # In this image-grounded assistant, colloquial count questions can omit the
    # word "image" when they explicitly ask how many supported objects there are.
    if not image_context and not (count_marker and (generic_object or target is not None)):
        return None

    # Explicit unsupported entities must remain out of scope rather than becoming "count all".
    unsupported = ("con cho", "con meo", "con chim", "nguoi", "xe may", "ghe", "banh mi", "remote", "cai vi")
    if target is None and any(term in q for term in unsupported):
        return None

    if any(term in q for term in ("bao nhieu loai", "may loai", "cac loai", "so loai", "kieu vat the")):
        return ("LIST", TARGET_ALL, "colloquial_phrase")
    if any(term in q for term in (
        "nhung vat the nao", "nhung doi tuong nao", "nhung do vat nao",
        "gom nhung gi", "co nhung gi", "liet ke",
    )):
        return ("LIST", TARGET_ALL, "colloquial_phrase")
    if any(term in q for term in ("o dau", "vi tri", "ben trai", "ben phai", "o giua", "phia nao")) and target is not None:
        return ("LOCATION", target, "colloquial_phrase")
    if any(term in q for term in ("co ... khong", "co khong", "co thay", "xuat hien", "nhin thay")) and target is not None:
        return ("EXIST", target, "colloquial_phrase")
    if count_marker:
        if target is not None:
            return ("COUNT", target, "colloquial_phrase")
        # A bare "how many in the picture?" asks for the total number of detections.
        return ("COUNT", TARGET_ALL, "colloquial_generic_count")
    return None


def template_key(text: str) -> str:
    key = canonical_question(text)
    key = re.sub(r"\b(?:bottle|cup|phone|book|mouse|box|toy_car)_obj\b", "OBJ", key)
    for prefix in POLITE_PREFIXES:
        key = re.sub(r"\b" + re.escape(prefix) + r"\b", " ", key)
    key = re.sub(r"\b(trong|buc|khung|hinh|anh|canh|nay|kia|day)\b", " IMG ", key)
    key = re.sub(r"\b\d+\b", " NUM ", key)
    return re.sub(r"\s+", " ", key).strip()


def make_vocab(texts) -> dict[str, int]:
    counts = Counter(token for text in texts for token in canonical_question(text).split())
    words = ["<pad>", "<unk>"] + [word for word, _ in counts.most_common(WORD_VOCAB_SIZE - 2)]
    words += [f"<extra_{idx}>" for idx in range(WORD_VOCAB_SIZE - len(words))]
    return {word: idx for idx, word in enumerate(words)}


def encode_words(text: str, vocab: dict[str, int]) -> list[int]:
    ids = [vocab.get(token, 1) for token in canonical_question(text).split()[:MAX_WORDS]]
    return ids + [0] * (MAX_WORDS - len(ids))


def encode_chars(text: str) -> list[int]:
    raw = normalize_question(text).encode("utf-8")[:MAX_CHARS]
    ids = [value + 2 for value in raw]
    return ids + [0] * (MAX_CHARS - len(ids))



def _augment_train_rows(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Add label-preserving object-alias variants on the training fold only."""
    rng = random.Random(seed)
    aliases_by_class: dict[str, list[str]] = {}
    for alias, class_name in OBJECT_ALIASES:
        aliases_by_class.setdefault(class_name, []).append(alias)
    rows = [(row.question, row.intent) for row in frame.itertuples(index=False)]
    for row in frame.itertuples(index=False):
        if row.intent == "OUT_OF_SCOPE":
            continue
        normalized = normalize_question(row.question)
        matched = next(((pattern, name, alias) for (alias, name), (pattern, _) in zip(OBJECT_ALIASES, ALIAS_PATTERNS)
                        if pattern.search(normalized)), None)
        if matched is None or rng.random() >= 0.8:
            continue
        pattern, class_name, source_alias = matched
        replacements = [alias for alias in aliases_by_class[class_name] if alias != source_alias]
        if not replacements:
            continue
        replacement = rng.choice(replacements)
        rows.append((pattern.sub(replacement, normalized, count=1), row.intent))
    # Cover colloquial operator forms absent from the clean benchmark phrasing.
    rows.extend([
        ("e thay trong anh bao nhieu vay day", "COUNT"),
        ("nhin buc hinh nay co may thu vay", "COUNT"),
        ("trong anh co bao nhieu do vay", "COUNT"),
        ("e trong hinh co chai nao khong", "EXIST"),
        ("thay chiec hop o dau trong anh vay", "LOCATION"),
        ("trong anh co bao nhieu loai do vay", "LIST"),
    ])
    return pd.DataFrame(rows, columns=["question", "intent"])


class IntentQADataset(Dataset):
    def __init__(self, frame: pd.DataFrame, vocab: dict[str, int]):
        self.words = torch.tensor([encode_words(q, vocab) for q in frame.question], dtype=torch.long)
        self.chars = torch.tensor([encode_chars(q) for q in frame.question], dtype=torch.long)
        self.intent = torch.tensor([INTENT_TO_ID[y] for y in frame.intent], dtype=torch.long)
        self.scope = (self.intent != INTENT_TO_ID["OUT_OF_SCOPE"]).long()
        self.operation = self.intent.clone()
        self.operation[self.intent == INTENT_TO_ID["OUT_OF_SCOPE"]] = -100
        self.target = torch.tensor(
            [target_for_question(q, y) for q, y in zip(frame.question, frame.intent)], dtype=torch.long
        )

    def __len__(self):
        return len(self.intent)

    def __getitem__(self, idx):
        return self.words[idx], self.chars[idx], self.intent[idx], self.scope[idx], self.operation[idx], self.target[idx]


class IntentSLMQA(nn.Module):
    """Word/character TextCNN with scope, intent-operation, and object-slot heads."""

    def __init__(self):
        super().__init__()
        self.word_embedding = nn.Embedding(WORD_VOCAB_SIZE, WORD_DIM, padding_idx=0)
        self.byte_embedding = nn.Embedding(BYTE_VOCAB_SIZE, BYTE_DIM, padding_idx=0)
        self.word_convs = nn.ModuleList([nn.Conv1d(WORD_DIM, WORD_FILTERS, k) for k in (2, 3, 4, 5)])
        self.byte_convs = nn.ModuleList([nn.Conv1d(BYTE_DIM, BYTE_FILTERS, k) for k in (3, 4, 5)])
        feature_dim = WORD_FILTERS * 4 + BYTE_FILTERS * 3
        self.fusion = nn.Linear(feature_dim, FUSION_DIM)
        self.norm = nn.LayerNorm(FUSION_DIM)
        self.dropout = nn.Dropout(0.4)
        self.scope_head = nn.Linear(FUSION_DIM, 2)
        self.operation_head = nn.Linear(FUSION_DIM, 4)
        self.target_head = nn.Linear(FUSION_DIM, len(TARGET_NAMES))

    @staticmethod
    def _masked_pool(conv, embeddings, mask):
        width = conv.kernel_size[0]
        values = F.relu(conv(embeddings.transpose(1, 2)))
        valid = mask.unfold(1, width, 1).any(dim=-1)
        return values.masked_fill(~valid.unsqueeze(1), -1e4).max(dim=-1).values

    def forward(self, words, chars):
        word_mask, char_mask = words.ne(0), chars.ne(0)
        word_emb, byte_emb = self.word_embedding(words), self.byte_embedding(chars)
        pooled = [self._masked_pool(conv, word_emb, word_mask) for conv in self.word_convs]
        pooled += [self._masked_pool(conv, byte_emb, char_mask) for conv in self.byte_convs]
        features = self.dropout(self.norm(F.relu(self.fusion(torch.cat(pooled, dim=1)))))
        return self.scope_head(features), self.operation_head(features), self.target_head(features)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _decode_intent(scope_logits, operation_logits):
    scope_probs = scope_logits.softmax(dim=-1)
    operation_probs = operation_logits.softmax(dim=-1)
    scope_choice = int(scope_probs.argmax(dim=-1).item())
    if scope_choice == 0:
        return "OUT_OF_SCOPE", float(scope_probs[0])
    operation_choice = int(operation_probs.argmax(dim=-1).item())
    return INTENT_NAMES[operation_choice], float(scope_probs[1] * operation_probs[operation_choice])


@torch.inference_mode()
def _evaluate(model, loader, device):
    model.eval()
    gold_intents, pred_intents = [], []
    gold_targets, pred_targets = [], []
    joint_correct = []
    for words, chars, intent, _, _, target in loader:
        scope_logits, operation_logits, target_logits = model(words.to(device), chars.to(device))
        scope_probs = scope_logits.softmax(-1).cpu()
        operation_probs = operation_logits.softmax(-1).cpu()
        target_pred = target_logits.argmax(-1).cpu()
        pred = torch.where(scope_probs.argmax(-1) == 0, INTENT_TO_ID["OUT_OF_SCOPE"], operation_probs.argmax(-1))
        gold_intents.extend(intent.tolist())
        pred_intents.extend(pred.tolist())
        valid_target = target.ne(-100)
        if valid_target.any():
            gold_targets.extend(target[valid_target].tolist())
            pred_targets.extend(target_pred[valid_target].tolist())
        for idx in range(len(intent)):
            intent_ok = int(pred[idx]) == int(intent[idx])
            target_ok = int(target[idx]) == -100 or int(target_pred[idx]) == int(target[idx])
            joint_correct.append(intent_ok and target_ok)
    intent_acc = accuracy_score(gold_intents, pred_intents)
    intent_f1 = f1_score(gold_intents, pred_intents, average="macro", zero_division=0)
    target_acc = accuracy_score(gold_targets, pred_targets) if gold_targets else 0.0
    joint_acc = float(np.mean(joint_correct)) if joint_correct else 0.0
    return {"intent_accuracy": float(intent_acc), "intent_macro_f1": float(intent_f1),
            "target_accuracy": float(target_acc), "joint_accuracy": joint_acc}


def train_intent_slm_qa_v2(
    data_csv="data/intent_train.csv",
    output_dir="intent/intent_slm_qa_v2",
    epochs=80,
    patience=12,
    batch_size=64,
    seed=42,
    resume=True,
):
    """Train the <=200k parser; answer generation remains grounded in detector boxes."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    data_csv, output_dir = Path(data_csv), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = output_dir / "best.pt", output_dir / "last.pt"
    frame = pd.read_csv(data_csv)
    if not {"question", "intent"}.issubset(frame.columns):
        raise ValueError(f"Expected question,intent columns in {data_csv}; got {list(frame.columns)}")
    frame = frame[["question", "intent"]].dropna().copy()
    frame["intent"] = frame.intent.astype(str).str.upper()
    frame = frame[frame.intent.isin(INTENT_NAMES)].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No supported intent labels were found in the training CSV.")

    groups = frame.question.map(template_key).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(frame.question, frame.intent, groups))
    train_frame = _augment_train_rows(frame.iloc[train_idx].reset_index(drop=True), seed)
    val_frame = frame.iloc[val_idx].reset_index(drop=True)
    vocab = make_vocab(train_frame.question)
    train_loader = DataLoader(IntentQADataset(train_frame, vocab), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(IntentQADataset(val_frame, vocab), batch_size=256, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntentSLMQA().to(device)
    nparams = count_parameters(model)
    if nparams >= MAX_PARAMS:
        raise RuntimeError(f"Intent SLM has {nparams:,} parameters; limit is < {MAX_PARAMS:,}.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    start_epoch, best_score, best_epoch, stale, history = 1, -1.0, 0, 0, []

    if resume and last_path.exists():
        try:
            saved = torch.load(last_path, map_location=device, weights_only=True)
            if (saved.get("architecture") == "IntentSLMQA-v2" and saved.get("max_epochs") == epochs
                    and saved.get("seed") == seed and saved.get("word_vocab") == vocab):
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
                scheduler.load_state_dict(saved["scheduler"])
                start_epoch = int(saved["epoch"]) + 1
                best_score = float(saved["best_score"])
                best_epoch = int(saved["best_epoch"])
                stale = int(saved["stale"])
                history = list(saved["history"])
                print(f"Resuming Intent SLM from epoch {start_epoch - 1}.")
        except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
            print(f"Ignoring incompatible last checkpoint ({exc}); starting fresh.")

    print(f"device={device}; train={len(train_frame)} val={len(val_frame)}; params={nparams:,}/{MAX_PARAMS:,}")
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        for words, chars, _, scope, operation, target in train_loader:
            words, chars = words.to(device), chars.to(device)
            scope, operation, target = scope.to(device), operation.to(device), target.to(device)
            scope_logits, operation_logits, target_logits = model(words, chars)
            loss = F.cross_entropy(scope_logits, scope)
            op_valid = operation.ne(-100)
            if op_valid.any():
                loss = loss + F.cross_entropy(operation_logits[op_valid], operation[op_valid])
            target_valid = target.ne(-100)
            if target_valid.any():
                loss = loss + 0.7 * F.cross_entropy(target_logits[target_valid], target[target_valid])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(words)
        scheduler.step()
        metrics = _evaluate(model, val_loader, device)
        score = 0.55 * metrics["intent_macro_f1"] + 0.45 * metrics["joint_accuracy"]
        history.append({"epoch": epoch, "train_loss": total_loss / max(len(train_frame), 1), **metrics,
                        "selection_score": score, "lr": scheduler.get_last_lr()[0]})
        improved = score > best_score + 1e-5
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({
                "architecture": "IntentSLMQA-v2", "model": model.state_dict(),
                "word_vocab": vocab, "byte_vocab_size": BYTE_VOCAB_SIZE,
                "intent_names": INTENT_NAMES, "target_names": TARGET_NAMES,
                "class_names": CLASS_NAMES, "class_vi": CLASS_VI,
                "params": nparams, "epoch": epoch, "validation": metrics,
                "normalization": "unicode accent folding; Vietnamese đ->d",
            }, best_path)
        else:
            stale += 1
        torch.save({
            "architecture": "IntentSLMQA-v2", "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "word_vocab": vocab, "epoch": epoch, "max_epochs": epochs,
            "best_score": best_score, "best_epoch": best_epoch, "stale": stale,
            "history": history, "seed": seed,
        }, last_path)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(
            f"{epoch:03d}: loss={history[-1]['train_loss']:.4f} "
            f"intent_acc={metrics['intent_accuracy']:.4f} intent_F1={metrics['intent_macro_f1']:.4f} "
            f"target_acc={metrics['target_accuracy']:.4f} joint_acc={metrics['joint_accuracy']:.4f} "
            f"best={best_score:.4f}@{best_epoch}"
        )
        if stale >= patience:
            break
    print(f"Saved best Intent SLM: {best_path} ({nparams:,} params)")
    return best_path


def _load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _parse_detection_rows(detector_output, min_confidence):
    if isinstance(detector_output, str):
        detector_output = json.loads(detector_output)
    if isinstance(detector_output, dict):
        detector_output = detector_output.get("detections", detector_output.get("predictions", []))
    rows = []
    for item in detector_output or []:
        try:
            class_id = int(item.get("class_id", item.get("class")))
            score = float(item.get("score", 1.0))
            box = [float(value) for value in item["bbox"]]
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if 0 <= class_id < len(CLASS_NAMES) and score >= min_confidence and len(box) == 4:
            rows.append({"class_id": class_id, "score": score, "bbox": box})
    return rows


class IntentSLMAssistant:
    """Classify a question, then answer it using detector JSON/box output."""

    def __init__(self, checkpoint, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = _load_checkpoint(checkpoint, self.device)
        if state.get("architecture") != "IntentSLMQA-v2":
            raise ValueError(f"Not an IntentSLMQA-v2 checkpoint: {checkpoint}")
        self.neural_only = state.get("inference_mode") == "neural_only"
        self.vocab = state["word_vocab"]
        self.model = IntentSLMQA().to(self.device)
        self.model.load_state_dict(state["model"], strict=True)
        self.model.eval()
        self.params = count_parameters(self.model)
        if self.params >= MAX_PARAMS:
            raise RuntimeError(f"Loaded model exceeds parameter limit: {self.params:,}")

    @torch.inference_mode()
    def classify(self, question, min_intent_confidence=0.50, min_target_confidence=0.35):
        words = torch.tensor([encode_words(question, self.vocab)], dtype=torch.long, device=self.device)
        chars = torch.tensor([encode_chars(question)], dtype=torch.long, device=self.device)
        scope_logits, operation_logits, target_logits = self.model(words, chars)
        intent, confidence = _decode_intent(scope_logits[0], operation_logits[0])
        target_probs = target_logits[0].softmax(-1)
        target_id = int(target_probs.argmax())
        target_conf = float(target_probs[target_id])
        target_source = "model"
        if not self.neural_only:
            colloquial_hint = _colloquial_intent_hint(question)
            if colloquial_hint is not None:
                intent, target_id, target_source = colloquial_hint
                confidence = max(confidence, 0.65)
                target_conf = 1.0
        if confidence < min_intent_confidence:
            intent = "OUT_OF_SCOPE"
        if not self.neural_only and target_source == "model" and intent != "OUT_OF_SCOPE":
            lexical_target = target_for_question(question, intent)
            if lexical_target != TARGET_UNSPECIFIED:
                target_id = lexical_target
                target_conf = 1.0
                target_source = "explicit_object_alias" if any(
                    pattern.search(normalize_question(question)) for pattern, _ in ALIAS_PATTERNS
                ) else "generic_all_objects"
        if intent == "OUT_OF_SCOPE" and self.neural_only:
            target_id = TARGET_UNSPECIFIED
            target_conf = 1.0
        elif target_conf < min_target_confidence:
            target_id = TARGET_UNSPECIFIED
        target = TARGET_NAMES[target_id]
        return {"intent": intent, "target": target, "confidence": confidence,
                "target_confidence": target_conf, "target_source": target_source}

    def answer(
        self,
        question,
        detector_output,
        image_size=(320, 240),
        min_detection_confidence=0.25,
        min_intent_confidence=0.50,
    ):
        parsed = self.classify(question, min_intent_confidence=min_intent_confidence)
        intent, target = parsed["intent"], parsed["target"]
        detections = _parse_detection_rows(detector_output, min_detection_confidence)
        width, height = map(float, image_size)
        if intent == "OUT_OF_SCOPE":
            answer = "Mình chỉ trả lời được câu hỏi về số lượng, sự xuất hiện, loại và vị trí của các vật thể trong ảnh."
            return {**parsed, "answer": answer}

        if target == "UNSPECIFIED":
            answer = "Bạn muốn hỏi nhóm vật thể nào? Mình nhận diện được chai, cốc, điện thoại, sách, chuột máy tính, hộp và xe đồ chơi."
            return {**parsed, "answer": answer}

        selected = detections if target == "ALL" else [d for d in detections if CLASS_NAMES[d["class_id"]] == target]
        if intent == "COUNT":
            noun = "vật thể" if target == "ALL" else CLASS_VI[CLASS_NAMES.index(target)]
            answer = f"Có {len(selected)} {noun} trong ảnh."
        elif intent == "EXIST":
            if target == "ALL":
                answer = "Có vật thể trong ảnh." if selected else "Không thấy vật thể nào trong ảnh."
            else:
                noun = CLASS_VI[CLASS_NAMES.index(target)]
                answer = f"Có {noun} trong ảnh." if selected else f"Không thấy {noun} trong ảnh."
        elif intent == "LIST":
            present_ids = sorted({d["class_id"] for d in detections})
            names = [CLASS_VI[idx] for idx in present_ids]
            if not names:
                answer = "Mình không phát hiện được vật thể nào trong ảnh."
            else:
                answer = f"Có {len(names)} loại vật thể: {', '.join(names)}."
        elif intent == "LOCATION":
            if not selected:
                noun = "vật thể nào" if target == "ALL" else CLASS_VI[CLASS_NAMES.index(target)]
                answer = f"Mình không thấy {noun} trong ảnh."
            else:
                locations = []
                for detection in selected:
                    x1, _, x2, _ = detection["bbox"]
                    cx = (x1 + x2) / 2.0
                    region = "bên trái" if cx < width / 3 else "ở giữa" if cx < 2 * width / 3 else "bên phải"
                    name = CLASS_VI[detection["class_id"]]
                    locations.append((name, region))
                if target == "ALL":
                    answer = "; ".join(f"{name}: {region}" for name, region in locations) + "."
                else:
                    regions = [region for _, region in locations]
                    answer = f"{CLASS_VI[CLASS_NAMES.index(target)]}: " + ", ".join(regions) + "."
        else:
            answer = "Mình chưa hiểu yêu cầu này."
        return {**parsed, "answer": answer, "detections_used": len(detections)}



def load_massive_locales(locales=("vi-VN", "en-US", "fr-FR", "es-ES"), split="train"):
    """Download selected MASSIVE partitions for auxiliary multilingual experiments.

    MASSIVE intent labels are not the image-task labels and must not be merged
    directly with COUNT/EXIST/LIST/LOCATION.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install `datasets` first: pip install datasets") from exc
    rows = []
    for locale in locales:
        part = load_dataset("AmazonScience/massive", locale, split=split)
        rows.extend({"question": row["utt"], "aux_intent": str(row["intent"]), "locale": row["locale"]}
                    for row in part)
    return pd.DataFrame(rows)

def main():
    parser = argparse.ArgumentParser(description="Train the under-200k Intent SLM + grounded answerer")
    parser.add_argument("--data", default="data/intent_train.csv")
    parser.add_argument("--output", default="intent/intent_slm_qa_v2")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    train_intent_slm_qa_v2(args.data, args.output, epochs=args.epochs,
                        batch_size=args.batch_size, resume=not args.no_resume)


if __name__ == "__main__":
    main()
