"""Fine-tune DistilBERT on the same articles and split as the TF-IDF models.

Run from backend/ (needs requirements-dl.txt; a CUDA GPU is strongly advised):
    python -m train.train_distilbert                # served model (setup B)
    python -m train.train_distilbert --setups A C   # cross-dataset setups only
    python -m train.train_distilbert --limit 2000   # quick trial run, saves nothing

Setup B (ISOT + external train splits) is the served model: its weights go to
ml_models/distilbert/ (git-ignored), its test metrics to metrics.json under
"distilbert", and its per-dataset scores to cross_dataset.json as setup B.
Setups A (ISOT only) and C (external only) are trained and scored for
cross_dataset.json only; their weights are not kept.

Method:
- Input: prepare_transformer_text (dateline, boilerplate and URLs removed;
  case, punctuation and stopwords kept), first MAX_LENGTH word-piece tokens.
- The articles, deduplication and 80/20 test split are those of the TF-IDF
  models (split on the clean_text column), so the test sets are identical.
- 10% of the training split (stratified) is held out for temperature
  scaling, so probabilities are calibrated; the model is fitted on the other
  90%. No hyperparameters were tuned.
- AdamW, learning rate 3e-5 with linear warm-up (6%) and decay, weight decay
  0.01, batch 16, 2 epochs, seed 42. fp32 by default: on GPUs without tensor
  cores (e.g. GTX 16xx) fp16 mixed precision is several times slower; pass
  --fp16 on GPUs that have them.
"""

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.services.transformer_model import (
    CALIBRATION_FILE,
    MAX_LENGTH,
    TRANSFORMER_DIR,
    TransformerClassifier,
)
from train.common import (
    RANDOM_STATE,
    _summary,
    evaluate,
    load_training_data,
    save_metrics,
    split_dataset,
)

MODEL_KEY = "distilbert"
DISPLAY_NAME = "DistilBERT"
BASE_MODEL = "distilbert/distilbert-base-uncased"

EPOCHS = 2
BATCH_SIZE = 16
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.06
VALIDATION_SHARE = 0.1

SETUP_NAMES = {
    "A": "Train on ISOT",
    "B": "Train on ISOT + external",
    "C": "Train on external only",
}


def _seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _splits(data, limit=None):
    """Per dataset: (train texts, train labels, test texts, test labels) of
    transformer_text, using the TF-IDF models' split."""
    out = {}
    for name, df in data.items():
        if df is None:
            continue
        X_train, X_test, y_train, y_test = split_dataset(df)
        if limit:  # trial runs: a stratified subset
            X_train, _, y_train, _ = train_test_split(
                X_train, y_train, train_size=min(limit, len(X_train) - 2),
                random_state=RANDOM_STATE, stratify=y_train)
            X_test, _, y_test, _ = train_test_split(
                X_test, y_test, train_size=min(limit // 4, len(X_test) - 2),
                random_state=RANDOM_STATE, stratify=y_test)
        texts = df["transformer_text"]
        out[name] = (
            texts.loc[X_train.index], y_train,
            texts.loc[X_test.index], y_test,
        )
    return out


def _fit_temperature(logits, labels):
    """Temperature T minimising the validation log-loss of softmax(logits / T)."""
    import torch

    logits = torch.tensor(logits, dtype=torch.float32)
    labels = torch.tensor(np.asarray(labels), dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.detach().exp())


def fine_tune(X_train, y_train, epochs=EPOCHS, max_length=MAX_LENGTH, fp16=False,
              log_every=200):
    """Fine-tune on X_train, calibrate on a held-out 10%. Returns
    (TransformerClassifier, info dict)."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    _seed(RANDOM_STATE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_SHARE,
        random_state=RANDOM_STATE, stratify=y_train)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2,
        id2label={0: "REAL", 1: "FAKE"}, label2id={"REAL": 0, "FAKE": 1},
    ).to(device)

    encoded = tokenizer(list(X_fit), truncation=True, max_length=max_length)
    labels = np.asarray(y_fit)
    steps_per_epoch = math.ceil(len(labels) / BATCH_SIZE)
    total_steps = steps_per_epoch * epochs

    no_decay = ("bias", "LayerNorm.weight")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ], lr=LEARNING_RATE)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(WARMUP_SHARE * total_steps), total_steps)
    amp = fp16 and device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    generator = np.random.default_rng(RANDOM_STATE)

    print(f"Fine-tuning {BASE_MODEL} on {len(labels)} articles "
          f"({len(y_val)} held out for calibration), {epochs} epochs, "
          f"{total_steps} steps, device {device}")
    started = time.perf_counter()
    model.train()
    step = 0
    for epoch in range(epochs):
        order = generator.permutation(len(labels))
        running = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            batch = tokenizer.pad(
                {"input_ids": [encoded["input_ids"][i] for i in idx],
                 "attention_mask": [encoded["attention_mask"][i] for i in idx]},
                return_tensors="pt").to(device)
            target = torch.tensor(labels[idx], device=device)
            with torch.autocast(device, enabled=amp):
                loss = model(**batch, labels=target).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item()
            if step % log_every == 0:
                elapsed = time.perf_counter() - started
                print(f"  epoch {epoch + 1} step {step}/{total_steps} "
                      f"loss {running / log_every:.4f} "
                      f"({elapsed / 60:.1f} min, ~{elapsed / step * (total_steps - step) / 60:.0f} min left)",
                      flush=True)
                running = 0.0
    train_seconds = time.perf_counter() - started

    classifier = TransformerClassifier(model, tokenizer, max_length=max_length)
    classifier.temperature = _fit_temperature(classifier.logits(X_val), y_val)
    print(f"Training took {train_seconds / 60:.1f} min; temperature {classifier.temperature:.3f}")

    info = {
        "fit_size": int(len(labels)),
        "validation_size": int(len(y_val)),
        "training_seconds": train_seconds,
        "temperature": classifier.temperature,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
    }
    return classifier, info


def _round(metrics):
    return {
        k: (round(v, 6) if isinstance(v, float) else v)
        for k, v in metrics.items()
        if k in ("accuracy", "precision", "recall", "f1", "roc_auc", "brier",
                 "confusion_matrix")
    }


def _save_cross_dataset(setup, train_size, train_seconds, scores):
    from train.cross_dataset import RESULTS_PATH

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    entry = results["models"].setdefault(
        MODEL_KEY, {"display_name": DISPLAY_NAME, "setups": {}})
    entry["setups"][setup] = {
        "train_size": int(train_size),
        "training_seconds": round(train_seconds, 1),
        "test": {name: _round(m) for name, m in scores.items()},
    }
    entry["setups"] = dict(sorted(entry["setups"].items()))
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved setup {setup} to {RESULTS_PATH}")


def _save_model(classifier, info, max_length):
    import torch
    import transformers

    TRANSFORMER_DIR.mkdir(parents=True, exist_ok=True)
    classifier.model.save_pretrained(TRANSFORMER_DIR)
    classifier.tokenizer.save_pretrained(TRANSFORMER_DIR)
    (TRANSFORMER_DIR / CALIBRATION_FILE).write_text(json.dumps({
        "temperature": classifier.temperature,
        "max_length": max_length,
        "base_model": BASE_MODEL,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **info,
    }, indent=2), encoding="utf-8")
    print(f"Saved {TRANSFORMER_DIR}")


def run_setup(setup, splits, data, save, epochs, max_length, fp16=False):
    parts = {"A": ["isot"], "B": ["isot", "external"], "C": ["external"]}[setup]
    if any(p not in splits for p in parts):
        raise SystemExit("WELFake not found: run python -m data.download_welfake")

    X_train = pd.concat([splits[p][0] for p in parts])
    y_train = pd.concat([splits[p][1] for p in parts])
    print(f"\n===== {DISPLAY_NAME}, setup {setup}: {SETUP_NAMES[setup]} =====")
    classifier, info = fine_tune(X_train, y_train, epochs, max_length, fp16)

    scores = {name: evaluate(classifier, s[2], s[3]) for name, s in splits.items()}
    for name, m in scores.items():
        print(f"{name:<9} accuracy {m['accuracy']:.4f}  F1 {m['f1']:.4f}  "
              f"ROC-AUC {m['roc_auc']:.4f}  Brier {m['brier']:.4f}")
    if not save:
        return

    _save_cross_dataset(setup, len(X_train), info["training_seconds"], scores)
    if setup != "B":
        return

    _save_model(classifier, info, max_length)
    X_test = pd.concat([s[2] for s in splits.values()])
    y_test = pd.concat([s[3] for s in splits.values()])
    metrics = evaluate(classifier, X_test, y_test)
    print(f"combined  accuracy {metrics['accuracy']:.4f}  F1 {metrics['f1']:.4f}")
    save_metrics(MODEL_KEY, {
        "display_name": DISPLAY_NAME,
        "file": f"{TRANSFORMER_DIR.name}/",
        "classifier": f"{BASE_MODEL} (fine-tuned, temperature-scaled)",
        "training_data": ["ISOT"] + (["WELFake (non-ISOT)"] if "external" in splits else []),
        "train_size": int(len(X_train)),
        "fit_size": info["fit_size"],
        "validation_size": info["validation_size"],
        "test_size": int(len(X_test)),
        "training_seconds": info["training_seconds"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": info["device"],
        "max_length": max_length,
        "epochs": epochs,
        "temperature": info["temperature"],
        **metrics,
        "by_test_set": {
            name: _summary(m) | {"size": int(len(splits[name][2]))}
            for name, m in scores.items()
        },
    }, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setups", nargs="+", choices=sorted(SETUP_NAMES), default=["B"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--fp16", action="store_true",
                        help="mixed precision (only faster on GPUs with tensor cores)")
    parser.add_argument("--limit", type=int, default=None,
                        help="trial run on a subset; nothing is saved")
    args = parser.parse_args(argv)

    data = load_training_data()
    splits = _splits(data, args.limit)
    for setup in args.setups:
        run_setup(setup, splits, data, save=args.limit is None,
                  epochs=args.epochs, max_length=args.max_length, fp16=args.fp16)


if __name__ == "__main__":
    main()
