"""Cross-dataset experiment: ISOT vs. WELFake's non-ISOT articles.

Run from backend/ (after python -m data.download_welfake):
    python -m train.cross_dataset

WELFake (Verma et al., 2021) merges Kaggle, McIntire, Reuters and BuzzFeed
Political articles. Its Reuters part is ISOT, so every WELFake article whose
cleaned text or title also appears in ISOT is removed; the rest is the
"external" set (other sources, never seen when training on ISOT).

Note: WELFake's documentation says label 0 = fake, but checked against the
~44k articles it shares with ISOT, 1 = fake and 0 = real (as in this project).

Each training setup is evaluated on both held-out test sets:
    A  ISOT train                  (= the models served by the app)
    B  ISOT train + external train
    C  external train only
Results go to ml_models/cross_dataset.json. Served models are not changed.
"""

import json
import re
import time
from datetime import datetime, timezone

import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from train import train_logistic, train_random_forest, train_svm
from train.common import (
    DATA_DIR,
    FAKE_LABEL,
    MODELS_DIR,
    RANDOM_STATE,
    REAL_LABEL,
    TEST_SIZE,
    evaluate,
    load_dataset,
    make_vectorizer,
    split_dataset,
)
from app.services.preprocessing import clean_text

WELFAKE_PATH = DATA_DIR / "external" / "WELFake_Dataset.csv"
RESULTS_PATH = MODELS_DIR / "cross_dataset.json"

MODEL_MODULES = (train_logistic, train_svm, train_random_forest)

SETUPS = {
    "A": "Train on ISOT",
    "B": "Train on ISOT + external",
    "C": "Train on external only",
}


def _normalise_title(title):
    return re.sub(r"[^a-z0-9]+", " ", str(title).lower()).strip()


def load_external(isot_raw):
    """WELFake minus anything that also appears in ISOT."""
    if not WELFAKE_PATH.exists():
        raise SystemExit(
            f"{WELFAKE_PATH} not found. Run: python -m data.download_welfake"
        )

    df = pd.read_csv(WELFAKE_PATH)
    stats = {"raw_articles": int(len(df))}

    df = df.dropna(subset=["text"]).copy()
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str).apply(clean_text)
    df = df[df["text"].str.strip() != ""]
    stats["after_empty_removed"] = int(len(df))

    isot_texts = set(isot_raw["text"])
    isot_titles = set(isot_raw["title_norm"]) - {""}
    df["title_norm"] = df["title"].fillna("").apply(_normalise_title)
    in_isot = df["text"].isin(isot_texts) | df["title_norm"].isin(isot_titles)
    stats["isot_overlap_removed"] = int(in_isot.sum())
    df = df[~in_isot]

    label_counts = df.groupby("text")["label"].nunique()
    conflicting = label_counts[label_counts > 1].index
    df = df[~df["text"].isin(conflicting)]
    stats["conflicting_dropped"] = int(len(conflicting))

    before = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    stats["duplicates_dropped"] = int(before - len(df))

    stats.update({
        "unique_articles": int(len(df)),
        "fake_articles": int((df["label"] == FAKE_LABEL).sum()),
        "real_articles": int((df["label"] == REAL_LABEL).sum()),
    })
    print("External set:", stats)
    return df[["text", "label"]], stats


def isot_reference():
    """Cleaned ISOT texts and normalised titles, for overlap removal."""
    fake = pd.read_csv(DATA_DIR / "Fake.csv")
    real = pd.read_csv(DATA_DIR / "True.csv")
    raw = pd.concat([fake, real], ignore_index=True)
    return pd.DataFrame({
        "text": raw["text"].fillna("").astype(str).apply(clean_text),
        "title_norm": raw["title"].fillna("").apply(_normalise_title),
    })


def _round(metrics):
    return {
        k: (round(v, 6) if isinstance(v, float) else v)
        for k, v in metrics.items()
        if k in ("accuracy", "precision", "recall", "f1", "roc_auc",
                 "confusion_matrix")
    }


def main():
    isot = load_dataset()
    external, external_stats = load_external(isot_reference())

    Xi_train, Xi_test, yi_train, yi_test = split_dataset(isot)
    Xe_train, Xe_test, ye_train, ye_test = split_dataset(external)

    train_sets = {
        "A": (Xi_train, yi_train),
        "B": (pd.concat([Xi_train, Xe_train]), pd.concat([yi_train, ye_train])),
        "C": (Xe_train, ye_train),
    }
    test_sets = {"isot": (Xi_test, yi_test), "external": (Xe_test, ye_test)}

    results = {}
    for module in MODEL_MODULES:
        key = module.MODEL_KEY
        results[key] = {"display_name": module.DISPLAY_NAME, "setups": {}}
        for setup, (X_train, y_train) in train_sets.items():
            pipeline = Pipeline([
                ("tfidf", make_vectorizer()),
                ("clf", clone(module.build_classifier())),
            ])
            start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            seconds = time.perf_counter() - start

            scores = {
                name: _round(evaluate(pipeline, X, y))
                for name, (X, y) in test_sets.items()
            }
            results[key]["setups"][setup] = {
                "train_size": int(len(X_train)),
                "training_seconds": round(seconds, 1),
                "test": scores,
            }
            print(
                f"{module.DISPLAY_NAME:<26} {setup}: "
                f"ISOT F1 {scores['isot']['f1']:.4f}  "
                f"external F1 {scores['external']['f1']:.4f}  "
                f"({seconds:.0f}s)"
            )

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "setups": SETUPS,
        "test_sets": {
            "isot": {"name": "ISOT test split", "size": int(len(Xi_test))},
            "external": {"name": "WELFake non-ISOT test split", "size": int(len(Xe_test))},
        },
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratified": True},
        "external_dataset": {
            "name": "WELFake (Verma et al., 2021), articles not in ISOT",
            "source": "https://doi.org/10.5281/zenodo.4561253",
            "license": "CC BY 4.0",
            **external_stats,
        },
        "models": results,
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
