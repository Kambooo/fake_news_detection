"""Helpers shared by the neural models' training scripts (train_distilbert.py,
train_lstm.py): seeding, the split, temperature scaling and the
cross-dataset rows. torch is imported inside the functions that need it."""

import json
import random

import numpy as np
from sklearn.model_selection import train_test_split

from train.common import RANDOM_STATE, split_dataset

SETUP_NAMES = {
    "A": "Train on ISOT",
    "B": "Train on ISOT + external",
    "C": "Train on external only",
}
SETUP_PARTS = {"A": ["isot"], "B": ["isot", "external"], "C": ["external"]}


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def neural_splits(data, limit=None):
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


def fit_temperature(logits, labels):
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


def round_scores(metrics):
    return {
        k: (round(v, 6) if isinstance(v, float) else v)
        for k, v in metrics.items()
        if k in ("accuracy", "precision", "recall", "f1", "roc_auc", "brier",
                 "confusion_matrix")
    }


def save_cross_dataset(model_key, display_name, setup, train_size, train_seconds, scores):
    """Add one setup's scores to cross_dataset.json, keeping everything else."""
    from train.cross_dataset import RESULTS_PATH

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    entry = results["models"].setdefault(
        model_key, {"display_name": display_name, "setups": {}})
    entry["setups"][setup] = {
        "train_size": int(train_size),
        "training_seconds": round(train_seconds, 1),
        "test": {name: round_scores(m) for name, m in scores.items()},
    }
    entry["setups"] = dict(sorted(entry["setups"].items()))
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved setup {setup} to {RESULTS_PATH}")
