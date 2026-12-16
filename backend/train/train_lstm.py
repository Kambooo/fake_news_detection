"""Train the BiLSTM on the same articles and split as the TF-IDF models.

Run from backend/ (needs requirements-dl.txt; a CUDA GPU is advised):
    python -m train.train_lstm                 # served model (setup B)
    python -m train.train_lstm --setups A C    # cross-dataset setups only
    python -m train.train_lstm --limit 2000    # quick trial run, saves nothing

Setup B (ISOT + external train splits) is the served model: its weights go to
ml_models/bilstm/ (git-ignored), its test metrics to metrics.json under
"bilstm", and its per-dataset scores to cross_dataset.json as setup B.
Setups A (ISOT only) and C (external only) are trained and scored for
cross_dataset.json only; their weights are not kept.

Method (app/services/lstm_model.py has the network and the input):
- Input: prepare_transformer_text, lowercased words (numbers -> <num>), the
  first MAX_LENGTH words. The vocabulary is the VOCAB_SIZE most frequent
  words seen at least MIN_COUNT times in the fitting part of the training
  split; other words are <unk>.
- The articles, deduplication and 80/20 test split are those of the other
  models (split on the clean_text column), so the test sets are identical.
- 10% of the training split (stratified) is held out: it picks the epoch
  (early stopping on its log-loss, patience 1) and fits the temperature, so
  probabilities are calibrated. The model is fitted on the other 90%.
- Trainable embeddings (no pretrained vectors), Adam, learning rate 1e-3,
  batch 64, at most MAX_EPOCHS epochs, gradient clipping 1.0, seed 42. No
  hyperparameters were tuned.
- Setup B also times inference on the CPU (the first CPU_TIMING_ARTICLES test
  articles: in batches, as evaluate() times every model, and one at a time,
  as the API runs it), since the app may run without a GPU.
"""

import argparse
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.services.lstm_model import (
    LSTM_DIR,
    MAX_LENGTH,
    LstmClassifier,
    build_network,
    build_vocab,
    encode,
    tokenize,
)
from train.common import RANDOM_STATE, _summary, evaluate, load_training_data, save_metrics
from train.neural import (
    SETUP_NAMES,
    SETUP_PARTS,
    fit_temperature,
    neural_splits,
    save_cross_dataset,
    seed_everything,
)

MODEL_KEY = "bilstm"
DISPLAY_NAME = "BiLSTM"

VOCAB_SIZE = 50_000
MIN_COUNT = 2
EMBEDDING_DIM = 128
HIDDEN_SIZE = 128
DROPOUT = 0.3
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 6
PATIENCE = 1
VALIDATION_SHARE = 0.1
CPU_TIMING_ARTICLES = 1000
CPU_TIMING_SINGLE = 200


def _batches(encoded, labels, order, device):
    import torch

    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        rows = [encoded[i] for i in idx]
        lengths = torch.tensor([len(r) for r in rows])
        ids = torch.zeros((len(rows), int(lengths.max())), dtype=torch.long)
        for row, values in enumerate(rows):
            ids[row, :len(values)] = torch.tensor(values)
        yield ids.to(device), lengths, torch.tensor(labels[idx], device=device)


def _validation_loss(network, encoded, labels, device):
    import torch

    network.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for ids, lengths, target in _batches(encoded, labels, np.arange(len(labels)), device):
            loss = torch.nn.functional.cross_entropy(network(ids, lengths), target, reduction="sum")
            total += loss.item()
            count += len(target)
    network.train()
    return total / count


def train(X_train, y_train, max_epochs=MAX_EPOCHS, max_length=MAX_LENGTH):
    """Fit on 90% of X_train, stop early and calibrate on the other 10%.
    Returns (LstmClassifier, info dict)."""
    import torch

    seed_everything(RANDOM_STATE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_SHARE,
        random_state=RANDOM_STATE, stratify=y_train)

    fit_tokens = [tokenize(t)[:max_length] for t in X_fit]
    vocab = build_vocab(fit_tokens, VOCAB_SIZE, MIN_COUNT)
    index = {word: i for i, word in enumerate(vocab)}
    encoded_fit = [encode(t, index, max_length) for t in fit_tokens]
    encoded_val = [encode(tokenize(t), index, max_length) for t in X_val]
    labels_fit, labels_val = np.asarray(y_fit), np.asarray(y_val)

    network = build_network(len(vocab), EMBEDDING_DIM, HIDDEN_SIZE, DROPOUT).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    generator = np.random.default_rng(RANDOM_STATE)
    print(f"Training {DISPLAY_NAME} on {len(labels_fit)} articles ({len(labels_val)} held out), "
          f"vocabulary {len(vocab)}, at most {max_epochs} epochs, device {device}")

    started = time.perf_counter()
    best_loss, best_state, best_epoch, history = float("inf"), None, 0, []
    network.train()
    for epoch in range(1, max_epochs + 1):
        running, seen = 0.0, 0
        for ids, lengths, target in _batches(encoded_fit, labels_fit,
                                             generator.permutation(len(labels_fit)), device):
            loss = torch.nn.functional.cross_entropy(network(ids, lengths), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            running += loss.detach().item() * len(target)
            seen += len(target)
        val_loss = _validation_loss(network, encoded_val, labels_val, device)
        history.append({"epoch": epoch, "train_loss": round(running / seen, 5),
                        "validation_loss": round(val_loss, 5)})
        print(f"  epoch {epoch}: train loss {running / seen:.4f}, validation loss {val_loss:.4f} "
              f"({(time.perf_counter() - started) / 60:.1f} min)", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    train_seconds = time.perf_counter() - started

    network.load_state_dict(best_state)
    classifier = LstmClassifier(network, vocab, max_length=max_length)
    classifier.temperature = fit_temperature(classifier.logits(X_val), y_val)
    print(f"Training took {train_seconds / 60:.1f} min; best epoch {best_epoch}; "
          f"temperature {classifier.temperature:.3f}")
    info = {
        "fit_size": int(len(labels_fit)),
        "validation_size": int(len(labels_val)),
        "training_seconds": round(train_seconds, 1),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "history": history,
        "vocabulary_size": len(vocab),
        "temperature": classifier.temperature,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
    }
    return classifier, info


def cpu_timing(classifier, texts):
    """Inference time per article on the CPU, in ms. Moves the network to the CPU."""
    import torch

    classifier.network.to("cpu")
    texts = list(texts)[:CPU_TIMING_ARTICLES]
    classifier.predict_proba(texts[:16])  # warm-up
    start = time.perf_counter()
    classifier.predict_proba(texts)
    batch_ms = (time.perf_counter() - start) * 1000 / len(texts)
    singles = texts[:CPU_TIMING_SINGLE]
    start = time.perf_counter()
    for text in singles:
        classifier.predict_proba([text])
    single_ms = (time.perf_counter() - start) * 1000 / len(singles)
    print(f"CPU ({torch.get_num_threads()} threads): {batch_ms:.2f} ms per article in batches, "
          f"{single_ms:.2f} ms one at a time")
    return {
        "cpu_inference_ms_per_article": round(batch_ms, 3),
        "cpu_ms_one_article": round(single_ms, 3),
        "cpu_timing": {"articles": len(texts), "one_at_a_time": len(singles),
                       "threads": torch.get_num_threads()},
    }


def _save_model(classifier, info):
    classifier.save(LSTM_DIR, {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **{k: v for k, v in info.items() if k != "temperature"},
    })
    print(f"Saved {LSTM_DIR}")


def run_setup(setup, splits, data, save, max_epochs, max_length):
    parts = SETUP_PARTS[setup]
    if any(p not in splits for p in parts):
        raise SystemExit("WELFake not found: run python -m data.download_welfake")

    X_train = pd.concat([splits[p][0] for p in parts])
    y_train = pd.concat([splits[p][1] for p in parts])
    print(f"\n===== {DISPLAY_NAME}, setup {setup}: {SETUP_NAMES[setup]} =====")
    classifier, info = train(X_train, y_train, max_epochs, max_length)

    scores = {name: evaluate(classifier, s[2], s[3]) for name, s in splits.items()}
    for name, m in scores.items():
        print(f"{name:<9} accuracy {m['accuracy']:.4f}  F1 {m['f1']:.4f}  "
              f"ROC-AUC {m['roc_auc']:.4f}  Brier {m['brier']:.4f}")
    if not save:
        return

    save_cross_dataset(MODEL_KEY, DISPLAY_NAME, setup, len(X_train), info["training_seconds"], scores)
    if setup != "B":
        return

    _save_model(classifier, info)
    X_test = pd.concat([s[2] for s in splits.values()])
    y_test = pd.concat([s[3] for s in splits.values()])
    metrics = evaluate(classifier, X_test, y_test)
    print(f"combined  accuracy {metrics['accuracy']:.4f}  F1 {metrics['f1']:.4f}")
    timing = cpu_timing(classifier, X_test)
    save_metrics(MODEL_KEY, {
        "display_name": DISPLAY_NAME,
        "file": f"{LSTM_DIR.name}/",
        "classifier": (f"BiLSTM ({EMBEDDING_DIM}-d trainable embeddings, {HIDDEN_SIZE} units per "
                       "direction, max + mean pooling; temperature-scaled)"),
        "training_data": ["ISOT"] + (["WELFake (non-ISOT)"] if "external" in splits else []),
        "train_size": int(len(X_train)),
        "fit_size": info["fit_size"],
        "validation_size": info["validation_size"],
        "test_size": int(len(X_test)),
        "training_seconds": info["training_seconds"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": info["device"],
        "max_length": max_length,
        "epochs": info["best_epoch"],
        "temperature": info["temperature"],
        **metrics,
        **timing,
        "by_test_set": {
            name: _summary(m) | {"size": int(len(splits[name][2]))}
            for name, m in scores.items()
        },
    }, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setups", nargs="+", choices=sorted(SETUP_NAMES), default=["B"])
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="most epochs (early stopping)")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--limit", type=int, default=None,
                        help="trial run on a subset; nothing is saved")
    args = parser.parse_args(argv)

    data = load_training_data()
    splits = neural_splits(data, args.limit)
    for setup in args.setups:
        run_setup(setup, splits, data, save=args.limit is None,
                  max_epochs=args.epochs, max_length=args.max_length)


if __name__ == "__main__":
    main()
