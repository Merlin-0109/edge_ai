"""MASSIVE-to-task transfer training for the <=200k Vietnamese image QA SLM.

Stage 1 learns multilingual intent features from MASSIVE. Stage 2 transfers the
shared byte/word TextCNN backbone and fine-tunes on the local image-question
labels. MASSIVE labels are never mapped to image-task labels.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from intent import intent_slm_qa_v2 as base
except ModuleNotFoundError:  # Also support `python intent/intent_slm_qa_v3.py` from project root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from intent import intent_slm_qa_v2 as base


FUSION_DIM = 140
MAX_PARAMS = 200_000
MASSIVE_REVISION = "1780c40cc36020fcd9f4e514d06eb33b0094472a"
MASSIVE_FILE = "all/train/0000.parquet"


def _build_base():
    """Construct the existing v2 architecture at a narrower transfer width."""
    old_dim = base.FUSION_DIM
    try:
        base.FUSION_DIM = FUSION_DIM
        return base.IntentSLMQA()
    finally:
        base.FUSION_DIM = old_dim


class MultilingualIntentPretrainer(nn.Module):
    def __init__(self, num_labels: int):
        super().__init__()
        self.encoder = _build_base()
        del self.encoder.scope_head
        del self.encoder.operation_head
        del self.encoder.target_head
        self.intent_head = nn.Linear(FUSION_DIM, num_labels)

    def forward(self, words, chars):
        net = self.encoder
        word_mask, char_mask = words.ne(0), chars.ne(0)
        word_emb, byte_emb = net.word_embedding(words), net.byte_embedding(chars)
        pooled = [net._masked_pool(conv, word_emb, word_mask) for conv in net.word_convs]
        pooled += [net._masked_pool(conv, byte_emb, char_mask) for conv in net.byte_convs]
        features = net.dropout(net.norm(F.relu(net.fusion(torch.cat(pooled, dim=1)))))
        return self.intent_head(features)


def _count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class _MassiveDataset(Dataset):
    def __init__(self, frame, vocab, labels):
        self.words = torch.tensor([base.encode_words(q, vocab) for q in frame.utt], dtype=torch.long)
        self.chars = torch.tensor([base.encode_chars(q) for q in frame.utt], dtype=torch.long)
        self.labels = torch.tensor([labels[x] for x in frame.intent], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.words[idx], self.chars[idx], self.labels[idx]


def download_massive(data_dir="data/intent_slm_v3/external/massive"):
    """Download the all-languages MASSIVE train parquet to a local data folder."""
    from huggingface_hub import hf_hub_download

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    local_path = data_dir / "massive-all-train.parquet"
    nested_path = data_dir / MASSIVE_FILE
    if not local_path.exists() and nested_path.exists() and nested_path.stat().st_size > 1_000_000:
        nested_path.replace(local_path)
    if not local_path.exists() or local_path.stat().st_size < 1_000_000:
        fetched = hf_hub_download(
            repo_id="AmazonScience/massive",
            repo_type="dataset",
            filename=MASSIVE_FILE,
            revision=MASSIVE_REVISION,
            local_dir=data_dir,
        )
        fetched = Path(fetched)
        if fetched.resolve() != local_path.resolve():
            fetched.replace(local_path)
    return local_path


def _load_massive(path, max_per_locale=8000, seed=42):
    frame = pd.read_parquet(path, columns=["locale", "intent", "utt"])
    frame = frame.dropna().drop_duplicates(subset=["locale", "utt"])
    frame["locale"] = frame.locale.astype(str)
    frame["intent"] = frame.intent.astype(str)
    # Preserve broad language coverage while limiting RAM on the local 16 GB machine.
    if max_per_locale and len(frame) > max_per_locale * frame.locale.nunique():
        sampled = [part.sample(n=min(len(part), max_per_locale), random_state=seed)
                   for _, part in frame.groupby("locale", sort=False)]
        frame = pd.concat(sampled, ignore_index=True)
    frame = frame.reset_index(drop=True)
    labels = {name: idx for idx, name in enumerate(sorted(frame.intent.unique()))}
    return frame, labels


def _evaluate_aux(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for words, chars, labels in loader:
            logits = model(words.to(device), chars.to(device))
            correct += int((logits.argmax(-1).cpu() == labels).sum())
            total += len(labels)
    return correct / max(total, 1)


def pretrain_massive(
    parquet_path=None,
    output_dir="intent/intent_slm_qa_v3/massive_pretrain",
    max_per_locale=2500,
    epochs=8,
    batch_size=256,
    seed=42,
):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = Path(parquet_path) if parquet_path else download_massive()
    frame, labels = _load_massive(parquet_path, max_per_locale=max_per_locale, seed=seed)
    # Hold out rows stratified by locale + intent for monitoring transfer-stage fit.
    rng = np.random.default_rng(seed)
    strata = frame.locale + "::" + frame.intent
    val_mask = np.zeros(len(frame), dtype=bool)
    for _, indices in frame.groupby(strata, sort=False).indices.items():
        indices = np.asarray(indices)
        if len(indices) > 1:
            val_mask[rng.choice(indices, size=max(1, int(round(0.08 * len(indices)))), replace=False)] = True
    train_frame, val_frame = frame.loc[~val_mask].reset_index(drop=True), frame.loc[val_mask].reset_index(drop=True)
    vocab = base.make_vocab(train_frame.utt)
    train_ds, val_ds = _MassiveDataset(train_frame, vocab, labels), _MassiveDataset(val_frame, vocab, labels)
    workers = 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers,
                              pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=workers,
                            pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultilingualIntentPretrainer(len(labels)).to(device)
    params = _count(model)
    if params >= MAX_PARAMS:
        raise RuntimeError(f"MASSIVE pretrainer has {params:,} parameters (limit < {MAX_PARAMS:,}).")
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    best_acc, best_epoch, history = -1.0, 0, []
    last_path, best_path = output_dir / "last.pt", output_dir / "best.pt"
    start_epoch = 1
    if last_path.exists():
        try:
            state = torch.load(last_path, map_location=device, weights_only=True)
            if (state.get("max_epochs") == epochs and state.get("seed") == seed
                    and state.get("vocab") == vocab and state.get("labels") == labels):
                model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                start_epoch = state["epoch"] + 1; best_acc = state["best_acc"]
                best_epoch = state["best_epoch"]; history = state["history"]
                print(f"Resuming MASSIVE pretrain at epoch {start_epoch}.")
        except (OSError, RuntimeError, KeyError, ValueError, TypeError):
            print("Existing MASSIVE last checkpoint is incompatible; starting fresh.")
    print(f"MASSIVE: train={len(train_ds):,}, val={len(val_ds):,}, locales={frame.locale.nunique()}, "
          f"intents={len(labels)}, params={params:,}, device={device}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        model.train(); total_loss = 0.0
        for step, (words, chars, y) in enumerate(train_loader, 1):
            words, chars, y = words.to(device, non_blocking=True), chars.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(words, chars); loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            if step % 100 == 0 or step == len(train_loader):
                print(f"massive epoch={epoch}/{epochs} batch={step}/{len(train_loader)} "
                      f"loss={total_loss / max(step * batch_size, 1):.4f}", flush=True)
        scheduler.step(); acc = _evaluate_aux(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": total_loss / len(train_ds), "val_accuracy": acc,
               "lr": scheduler.get_last_lr()[0]}; history.append(row)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            torch.save({"architecture": "IntentSLM-v3-massive-140", "model": model.state_dict(),
                        "vocab": vocab, "labels": labels, "params": params,
                        "epoch": epoch, "val_accuracy": acc}, best_path)
        torch.save({"architecture": "IntentSLM-v3-massive-140", "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "vocab": vocab, "labels": labels, "params": params, "epoch": epoch,
                    "max_epochs": epochs, "seed": seed, "best_acc": best_acc,
                    "best_epoch": best_epoch, "history": history}, last_path)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(f"MASSIVE epoch {epoch}: val_acc={acc:.4f}, best={best_acc:.4f}@{best_epoch}", flush=True)
    return best_path


def _load_encoder_from_massive(task_model, pretrain_path, device, task_vocab):
    state = torch.load(pretrain_path, map_location=device, weights_only=True)
    source = state["model"]
    target = task_model.state_dict()
    copied = 0
    for key, value in source.items():
        if key.startswith("encoder."):
            dest_key = key[len("encoder."):]
            # Vocab indices are corpus-specific. Copy matching word rows by token,
            # while the byte encoder and convolution weights transfer directly.
            if dest_key == "word_embedding.weight":
                old_vocab = state["vocab"]
                remapped = target[dest_key].clone()
                for token, new_idx in task_vocab.items():
                    old_idx = old_vocab.get(token)
                    if old_idx is not None and new_idx < len(remapped):
                        remapped[new_idx] = value[old_idx]
                remapped[0].zero_()
                target[dest_key] = remapped
                copied += 1
                continue
            if dest_key in target and target[dest_key].shape == value.shape:
                target[dest_key] = value
                copied += 1
    task_model.load_state_dict(target, strict=True)
    return copied, state


def _expand_v2_checkpoint(narrow_checkpoint, output_path):
    """Zero-pad 140-wide task weights into the original 145-wide v2 ABI."""
    narrow = torch.load(narrow_checkpoint, map_location="cpu", weights_only=True)
    state = narrow["model"]
    expanded = base.IntentSLMQA().state_dict()
    for key, value in state.items():
        if key not in expanded:
            continue
        dest = expanded[key]
        if dest.shape == value.shape:
            expanded[key] = value
        elif key == "fusion.weight":
            dest[:FUSION_DIM] = value
            expanded[key] = dest
        elif key == "fusion.bias":
            dest[:FUSION_DIM] = value
            expanded[key] = dest
        elif key == "norm.weight":
            dest[:FUSION_DIM] = value
            dest[FUSION_DIM:] = 1.0
            expanded[key] = dest
        elif key == "norm.bias":
            dest[:FUSION_DIM] = value
            expanded[key] = dest
        elif key.endswith("_head.weight") and dest.shape[1] == base.FUSION_DIM:
            dest[:, :FUSION_DIM] = value
            expanded[key] = dest
        elif key.endswith("_head.bias") and dest.shape[0] == value.shape[0]:
            expanded[key] = value
    checkpoint = {
        "architecture": "IntentSLMQA-v2", "model": expanded,
        "word_vocab": narrow["word_vocab"], "byte_vocab_size": base.BYTE_VOCAB_SIZE,
        "intent_names": base.INTENT_NAMES, "target_names": base.TARGET_NAMES,
        "class_names": base.CLASS_NAMES, "class_vi": base.CLASS_VI,
        "params": base.count_parameters(base.IntentSLMQA()),
        "epoch": narrow["epoch"], "validation": narrow["validation"],
        "inference_mode": "neural_only",
        "pretrained_on": "MASSIVE multilingual intent classification; fine-tuned on local task",
    }
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    return output_path


def train_task(
    pretrain_checkpoint,
    data_csv="data/intent_train.csv",
    output_dir="intent/intent_slm_qa_v3/task_finetune",
    epochs=80,
    patience=12,
    batch_size=64,
    seed=42,
    resume=True,
):
    """Fine-tune the under-200k task student, then export as v2-compatible best/last."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = output_dir / "best.pt", output_dir / "last.pt"
    frame = pd.read_csv(data_csv)
    if not {"question", "intent"}.issubset(frame.columns):
        raise ValueError(f"Expected question,intent columns in {data_csv}; got {list(frame.columns)}")
    if "variant" in frame.columns:
        synthetic_train = frame.loc[frame.variant.eq("intent_paraphrase"), ["question", "intent"]].copy()
        frame = frame.loc[~frame.variant.eq("intent_paraphrase")].copy()
    else:
        synthetic_train = pd.DataFrame(columns=["question", "intent"])
    if "source_id" in frame.columns:
        source_groups = frame["source_id"].fillna(frame.get("question_id", frame.index)).astype(str).to_numpy()
    else:
        source_groups = frame.question.map(base.template_key).to_numpy()
    frame = frame[["question", "intent"]].dropna().copy()
    frame["intent"] = frame.intent.astype(str).str.upper()
    frame = frame[frame.intent.isin(base.INTENT_NAMES)].reset_index(drop=True)
    splitter = base.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(frame.question, frame.intent, source_groups))
    train_frame = pd.concat([
        frame.iloc[train_idx].reset_index(drop=True), synthetic_train.reset_index(drop=True)
    ], ignore_index=True)
    train_frame = base._augment_train_rows(train_frame, seed)
    val_frame = frame.iloc[val_idx].reset_index(drop=True)
    vocab = base.make_vocab(train_frame.question)
    train_loader = DataLoader(base.IntentQADataset(train_frame, vocab), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(base.IntentQADataset(val_frame, vocab), batch_size=256, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_base().to(device); nparams = _count(model)
    if nparams >= MAX_PARAMS:
        raise RuntimeError(f"Task student has {nparams:,} parameters; limit < {MAX_PARAMS:,}.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    start_epoch, best_score, best_epoch, stale, history = 1, -1.0, 0, 0, []
    if resume and last_path.exists():
        try:
            saved = torch.load(last_path, map_location=device, weights_only=True)
            if saved.get("architecture") == "IntentSLMQA-v3-task-140" and saved.get("max_epochs") == epochs and saved.get("seed") == seed and saved.get("word_vocab") == vocab:
                model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
                scheduler.load_state_dict(saved["scheduler"]); start_epoch = saved["epoch"] + 1
                best_score, best_epoch, stale, history = saved["best_score"], saved["best_epoch"], saved["stale"], saved["history"]
                print(f"Resuming task fine-tuning at epoch {start_epoch}.")
        except (OSError, RuntimeError, KeyError, ValueError, TypeError):
            print("Existing task last checkpoint is incompatible; starting from MASSIVE weights.")
    if start_epoch == 1:
        copied, _ = _load_encoder_from_massive(model, pretrain_checkpoint, device, vocab)
        print(f"Loaded {copied} shared tensors from MASSIVE. task params={nparams:,}, device={device}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        model.train(); total_loss = 0.0
        for words, chars, _, scope, operation, target in train_loader:
            words, chars = words.to(device), chars.to(device)
            scope, operation, target = scope.to(device), operation.to(device), target.to(device)
            scope_logits, operation_logits, target_logits = model(words, chars)
            loss = F.cross_entropy(scope_logits, scope)
            valid = operation.ne(-100)
            if valid.any(): loss = loss + F.cross_entropy(operation_logits[valid], operation[valid])
            valid = target.ne(-100)
            if valid.any():
                per_target_loss = F.cross_entropy(target_logits[valid], target[valid], reduction="none")
                target_weights = torch.where(target[valid] == base.TARGET_ALL, 1.5, 1.0)
                loss = loss + 0.7 * (per_target_loss * target_weights).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step()
            total_loss += float(loss.detach()) * len(words)
        scheduler.step(); metrics = base._evaluate(model, val_loader, device)
        score = 0.55 * metrics["intent_macro_f1"] + 0.45 * metrics["joint_accuracy"]
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_frame), **metrics,
                        "selection_score": score, "lr": scheduler.get_last_lr()[0]})
        if score > best_score + 1e-5:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({"architecture": "IntentSLMQA-v3-task-140", "model": model.state_dict(),
                        "word_vocab": vocab, "epoch": epoch, "validation": metrics}, best_path)
        else: stale += 1
        torch.save({"architecture": "IntentSLMQA-v3-task-140", "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "word_vocab": vocab, "epoch": epoch, "max_epochs": epochs, "seed": seed,
                    "best_score": best_score, "best_epoch": best_epoch, "stale": stale,
                    "history": history, "validation": metrics}, last_path)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(f"task epoch {epoch}: loss={history[-1]['train_loss']:.4f}, "
              f"intent_acc={metrics['intent_accuracy']:.4f}, intent_F1={metrics['intent_macro_f1']:.4f}, "
              f"target_acc={metrics['target_accuracy']:.4f}, joint_acc={metrics['joint_accuracy']:.4f}, "
              f"best={best_score:.4f}@{best_epoch}", flush=True)
        # Keep a V2-compatible inference checkpoint after every epoch, including the last.
        _expand_v2_checkpoint(best_path, output_dir / "best_v2_compatible.pt")
        _expand_v2_checkpoint(last_path, output_dir / "last_v2_compatible.pt")
        if stale >= patience: break
    print(f"Saved task best: {best_path}; V2-compatible: {output_dir / 'best_v2_compatible.pt'}", flush=True)
    return output_dir / "best_v2_compatible.pt"


def run_pipeline():
    massive_path = download_massive()
    pretrain_best = pretrain_massive(massive_path)
    return train_task(pretrain_best)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/intent_train.csv")
    parser.add_argument("--output", default="intent/intent_slm_qa_v3")
    parser.add_argument("--max-per-locale", type=int, default=2500)
    parser.add_argument("--pretrain-epochs", type=int, default=8)
    parser.add_argument("--task-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    data_dir = Path(args.output)
    parquet = download_massive()
    massive_best = pretrain_massive(parquet, output_dir=data_dir / "massive_pretrain",
                                    max_per_locale=args.max_per_locale,
                                    epochs=args.pretrain_epochs, batch_size=args.batch_size)
    best = train_task(massive_best, data_csv=args.data, output_dir=data_dir / "task_finetune",
                      epochs=args.task_epochs)
    print(f"Final V2-compatible checkpoint: {best}", flush=True)


if __name__ == "__main__":
    main()
