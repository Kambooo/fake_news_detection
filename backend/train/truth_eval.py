"""The served style models on labels from a fact-checker (LIAR).

Run from backend/ after python -m data.download_liar (WELFake is needed too,
for the overlap check):
    python -m train.truth_eval            # -> ml_models/truth_eval.json (~15 min, most of
                                          # it cleaning the training articles for the overlap check)

Trains nothing and changes no model file. Every served model (the four TF-IDF
pipelines, plus the BiLSTM and DistilBERT where PyTorch and their weights are
present) scores every LIAR statement left after cleaning (train/liar.py). FAKE
is the positive class and a prediction is FAKE when P(FAKE) >= 0.5, as in
training.

LIAR's items are one-sentence statements rated by PolitiFact; the models were
trained on whole articles labelled by their publisher. A score near chance is
the expected outcome and the point of the table: the style signal the models
learnt says little about whether a claim is true.

For each mapping (train/liar.py MAPPINGS): accuracy, precision, recall, F1,
ROC-AUC, Brier, the share predicted REAL and the confusion matrix, with 95%
percentile bootstrap intervals for accuracy, F1 and ROC-AUC (1,000 resamples,
seed 42, the same resamples for every model), and the majority-class baseline.
For each of the six ratings: the mean P(FAKE) and the share predicted FAKE.
"""

import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data.download_liar import SHA256, URL
from train.common import (
    FAKE_LABEL,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REAL_LABEL,
    load_training_data,
    split_dataset,
)
from train.liar import (
    LEFT_OUT,
    MAPPINGS,
    MIN_CONTAINED_TOKENS,
    RATINGS,
    binary_labels,
    load_liar,
)
from train.significance import accuracy_f1, interval, load_models, metric_samples

RESULTS_PATH = MODELS_DIR / "truth_eval.json"
RESAMPLES = 1000
SEED = RANDOM_STATE
THRESHOLD = 0.5
NEURAL_INPUTS = ("sequence", "transformer")


def _r(value, digits=6):
    return round(float(value), digits)


def score_models(models, df):
    """{name: P(FAKE) per statement}. The TF-IDF pipelines read df["text"]
    (clean_text), the neural models df["transformer_text"], as in the API."""
    p_fake = {}
    for name, model in models.items():
        column = "transformer_text" if getattr(model, "input_kind", None) in NEURAL_INPUTS else "text"
        start = time.perf_counter()
        fake_column = list(model.classes_).index(FAKE_LABEL)
        p_fake[name] = np.asarray(model.predict_proba(df[column]))[:, fake_column]
        print(f"{name:<14} scored {len(df)} statements in {time.perf_counter() - start:.1f}s")
    return p_fake


def resample_indices(n, resamples=RESAMPLES, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def binary_metrics(y, p_fake, idx):
    """Test-set metrics with FAKE as the positive class, and bootstrap
    intervals over the resamples idx (rows of statement indices)."""
    y, p_fake = np.asarray(y, dtype=int), np.asarray(p_fake, dtype=float)
    pred = (p_fake >= THRESHOLD).astype(int)
    accuracy, f1 = accuracy_f1(y, pred)
    accuracy_samples, f1_samples = metric_samples(y, pred, idx)
    auc = roc_auc_score(y, p_fake)
    # ROC-AUC needs both classes; only a tiny sample can draw a resample without one.
    auc_samples = np.array([roc_auc_score(y[i], p_fake[i]) for i in idx if 0 < y[i].sum() < len(i)])
    return {
        "accuracy": _r(accuracy),
        "precision": _r(precision_score(y, pred, pos_label=FAKE_LABEL, zero_division=0)),
        "recall": _r(recall_score(y, pred, pos_label=FAKE_LABEL, zero_division=0)),
        "f1": _r(f1),
        "roc_auc": _r(auc),
        "brier": _r(brier_score_loss(y, p_fake, pos_label=FAKE_LABEL)),
        "share_predicted_real": _r((pred == REAL_LABEL).mean()),
        # rows = true [REAL, FAKE], columns = predicted [REAL, FAKE]
        "confusion_matrix": confusion_matrix(y, pred, labels=[REAL_LABEL, FAKE_LABEL]).tolist(),
        "intervals": {
            "accuracy": interval(accuracy, accuracy_samples),
            "f1": interval(f1, f1_samples),
            "roc_auc": interval(auc, auc_samples),
        },
    }


def baseline(y):
    """What needs no model: always answering the majority class, and the
    Brier score of always giving the share of FAKE statements."""
    share_fake = float(np.mean(np.asarray(y) == FAKE_LABEL))
    return {
        "majority_class": "FAKE" if share_fake >= 0.5 else "REAL",
        "majority_accuracy": _r(max(share_fake, 1 - share_fake)),
        "always_fake_f1": _r(2 * share_fake / (1 + share_fake)),
        "base_rate_brier": _r(share_fake * (1 - share_fake)),
    }


def by_rating(ratings, p_fake):
    """Mean P(FAKE) and share predicted FAKE for each PolitiFact rating."""
    ratings, p_fake = np.asarray(ratings), np.asarray(p_fake, dtype=float)
    out = {}
    for rating in RATINGS:
        mask = ratings == rating
        n = int(mask.sum())
        out[rating] = {
            "statements": n,
            "mean_p_fake": _r(p_fake[mask].mean()) if n else None,
            "share_predicted_fake": _r((p_fake[mask] >= THRESHOLD).mean()) if n else None,
        }
    return out


def evaluate(ratings, p_fake):
    """Every mapping's metrics and baseline, and the per-rating summary."""
    ratings = np.asarray(ratings)
    mappings, models = {}, {name: {} for name in p_fake}
    for mapping, sides in MAPPINGS.items():
        labels = binary_labels(ratings, mapping)
        keep = labels != LEFT_OUT
        y = labels[keep]
        idx = resample_indices(len(y))
        mappings[mapping] = {
            "FAKE": list(sides["FAKE"]),
            "REAL": list(sides["REAL"]),
            "left_out": [r for r in RATINGS if r not in sides["FAKE"] + sides["REAL"]],
            "statements": int(len(y)),
            "fake": int((y == FAKE_LABEL).sum()),
            "real": int((y == REAL_LABEL).sum()),
            "baseline": baseline(y),
        }
        for name, p in p_fake.items():
            models[name][mapping] = binary_metrics(y, np.asarray(p)[keep], idx)
    for name, p in p_fake.items():
        models[name]["by_rating"] = by_rating(ratings, p)
    return mappings, models


def main():
    data = load_training_data()
    if data["external"] is None:
        raise SystemExit("Needs WELFake for the overlap check: python -m data.download_welfake")
    training_texts = pd.concat([split_dataset(data[name])[0] for name in ("isot", "external")])
    liar = load_liar(training_texts.tolist())
    print("LIAR:", json.dumps(liar.attrs["stats"]))

    models, unavailable = load_models()
    p_fake = score_models(models, liar)
    mappings, results = evaluate(liar["rating"].to_numpy(), p_fake)

    served = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["models"]
    for name in results:
        results[name] = {
            "display_name": served[name]["display_name"],
            "trained_at": served[name].get("trained_at"),
            **results[name],
        }
    output = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "The served style models (nothing retrained) on LIAR statements rated by "
                "PolitiFact. The items are one-sentence statements, not articles, and the "
                "labels rate the claim, not the publisher.",
        "dataset": {
            "name": "LIAR (Wang, 2017), train + valid + test",
            "source": URL,
            "sha256": SHA256,
            "license": "research use only; the original sources keep the copyright (LIAR README)",
            **liar.attrs["stats"],
        },
        "method": {
            "positive_class": "FAKE",
            "threshold": THRESHOLD,
            "bootstrap_resamples": RESAMPLES,
            "seed": SEED,
            "overlap_check": "training splits of ISOT and WELFake (non-ISOT): same cleaned text, "
                             f"or the whole cleaned statement (at least {MIN_CONTAINED_TOKENS} "
                             "words) inside a cleaned training article",
        },
        "mappings": mappings,
        "models": results,
        "unavailable": unavailable,
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    for mapping in MAPPINGS:
        print(f"\n{mapping}: {mappings[mapping]['statements']} statements, "
              f"baseline accuracy {mappings[mapping]['baseline']['majority_accuracy']:.3f}")
        for name, entry in results.items():
            m = entry[mapping]
            auc = m["intervals"]["roc_auc"]
            print(f"  {name:<14} acc {m['accuracy']:.3f}  F1 {m['f1']:.3f}  "
                  f"AUC {m['roc_auc']:.3f} [{auc['low']:.3f}, {auc['high']:.3f}]  "
                  f"Brier {m['brier']:.3f}  predicted REAL {m['share_predicted_real']:.3f}")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
