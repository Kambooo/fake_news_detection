"""Shared data loading, splitting, training and evaluation for all models.

Served models are trained on ISOT plus the external (non-ISOT WELFake)
articles when data/external/WELFake_Dataset.csv exists, otherwise on ISOT
only. Each dataset gets its own stratified train/test split; the train parts
are combined and every model is saved as a single sklearn Pipeline (TF-IDF +
classifier), so the vectorizer used at inference is always the one fitted on
that model's training data. Test-set metrics (combined and per dataset) are
written to ml_models/metrics.json, which the API serves.
"""

import json
import time
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.services.preprocessing import clean_text, prepare_transformer_text

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "ml_models"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

FAKE_LABEL = 1
REAL_LABEL = 0


@lru_cache(maxsize=1)
def _isot_cleaned():
    """Fake.csv + True.csv with cleaned text (cached: cleaning is the slow part).

    "text" is the TF-IDF input; "transformer_text" is the lightly cleaned
    text for DistilBERT. Deduplication and splitting use "text", so both
    kinds of model see the same articles in the same split."""
    fake = pd.read_csv(DATA_DIR / "Fake.csv")
    real = pd.read_csv(DATA_DIR / "True.csv")
    fake["label"] = FAKE_LABEL
    real["label"] = REAL_LABEL
    df = pd.concat([fake, real], ignore_index=True)
    raw = df["text"].fillna("").astype(str)
    df["text"] = raw.apply(clean_text)
    df["transformer_text"] = raw.apply(prepare_transformer_text)
    return df[["title", "text", "transformer_text", "label"]]


def load_dataset():
    """Load, clean and deduplicate ISOT (Fake.csv + True.csv).

    Cleaning statistics are stored in df.attrs["stats"] for metrics.json.
    """
    df = _isot_cleaned().copy()
    raw_count = len(df)

    # Drop articles with no usable text after cleaning.
    df = df[df["text"].str.strip() != ""]
    empty_dropped = raw_count - len(df)

    # Drop texts that appear with both labels (ambiguous), then exact duplicates.
    label_counts = df.groupby("text")["label"].nunique()
    conflicting = label_counts[label_counts > 1].index
    df = df[~df["text"].isin(conflicting)]

    before_dedup = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)

    df.attrs["stats"] = {
        "raw_articles": int(raw_count),
        "empty_dropped": int(empty_dropped),
        "conflicting_dropped": int(len(conflicting)),
        "duplicates_dropped": int(before_dedup - len(df)),
        "unique_articles": int(len(df)),
        "fake_articles": int((df["label"] == FAKE_LABEL).sum()),
        "real_articles": int((df["label"] == REAL_LABEL).sum()),
    }

    stats = df.attrs["stats"]
    print(
        f"Loaded {raw_count} articles: dropped {empty_dropped} empty, "
        f"{stats['conflicting_dropped']} conflicting texts, "
        f"{stats['duplicates_dropped']} duplicates -> {len(df)} unique "
        f"({stats['fake_articles']} fake, {stats['real_articles']} real)"
    )
    return df


def split_dataset(df):
    """Stratified train/test split shared by every model."""
    return train_test_split(
        df["text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )


def make_vectorizer():
    return TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def evaluate(pipeline, X_test, y_test):
    """Test-set metrics. FAKE (label 1) is the positive class."""
    start = time.perf_counter()
    probabilities = pipeline.predict_proba(X_test)
    inference_seconds = time.perf_counter() - start

    fake_column = list(pipeline.classes_).index(FAKE_LABEL)
    fake_probability = probabilities[:, fake_column]
    predictions = (fake_probability >= 0.5).astype(int)

    report = classification_report(
        y_test,
        predictions,
        labels=[REAL_LABEL, FAKE_LABEL],
        target_names=["REAL", "FAKE"],
        output_dict=True,
    )

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, pos_label=FAKE_LABEL),
        "recall": recall_score(y_test, predictions, pos_label=FAKE_LABEL),
        "f1": f1_score(y_test, predictions, pos_label=FAKE_LABEL),
        "roc_auc": roc_auc_score(y_test, fake_probability),
        # Mean squared error of the FAKE probability (0 = perfect). Low only
        # if the probabilities are both accurate and well calibrated.
        "brier": brier_score_loss(y_test, fake_probability, pos_label=FAKE_LABEL),
        # rows = true [REAL, FAKE], columns = predicted [REAL, FAKE]
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[REAL_LABEL, FAKE_LABEL]
        ).tolist(),
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": int(report[label]["support"]),
            }
            for label in ("REAL", "FAKE")
        },
        # TF-IDF transform + predict_proba on already-cleaned text.
        "inference_ms_per_article": inference_seconds * 1000 / len(X_test),
    }


def load_training_data():
    """{"isot": df, "external": df or None} - external if WELFake is downloaded."""
    from train.external import external_available, isot_reference, load_external

    isot = load_dataset()
    if not external_available():
        print("WELFake not found (python -m data.download_welfake): "
              "training on ISOT only.")
        return {"isot": isot, "external": None}

    external, stats = load_external(isot_reference())
    external.attrs["stats"] = stats
    return {"isot": isot, "external": external}


def save_metrics(key, entry, data):
    """Merge one model's entry into ml_models/metrics.json."""
    if METRICS_PATH.exists():
        data_json = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    else:
        data_json = {"models": {}}

    external = data["external"]
    data_json["dataset"] = {
        "isot": data["isot"].attrs.get("stats", {}),
        "external": (
            {
                "name": "WELFake (Verma et al., 2021), articles not in ISOT",
                "source": "https://doi.org/10.5281/zenodo.4561253",
                "license": "CC BY 4.0",
                **external.attrs.get("stats", {}),
            }
            if external is not None
            else None
        ),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified": True,
        "positive_class": "FAKE",
    }
    data_json["models"][key] = entry

    METRICS_PATH.write_text(json.dumps(data_json, indent=2), encoding="utf-8")


def _summary(metrics):
    return {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1",
                                     "roc_auc", "brier", "confusion_matrix")}


def train_and_save(key, filename, display_name, classifier, data=None):
    """Fit TF-IDF + classifier on the combined train splits, evaluate on the
    combined and per-dataset test splits, save the pipeline to
    ml_models/<filename>.pkl and its metrics under models[<key>] in
    ml_models/metrics.json. <key> is the API model name."""
    if data is None:
        data = load_training_data()

    splits = {"isot": split_dataset(data["isot"])}
    if data["external"] is not None:
        splits["external"] = split_dataset(data["external"])

    X_train = pd.concat([s[0] for s in splits.values()])
    y_train = pd.concat([s[2] for s in splits.values()])
    X_test = pd.concat([s[1] for s in splits.values()])
    y_test = pd.concat([s[3] for s in splits.values()])

    pipeline = Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", classifier),
    ])

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    metrics = evaluate(pipeline, X_test, y_test)
    by_test_set = {
        name: _summary(evaluate(pipeline, s[1], s[3])) | {"size": int(len(s[1]))}
        for name, s in splits.items()
    }

    print(f"\n===== {display_name} =====")
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  "
          f"Training time: {train_seconds:.1f}s  "
          f"Inference: {metrics['inference_ms_per_article']:.3f} ms/article")
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        per_set = "  ".join(f"{k} {v[name]:.4f}" for k, v in by_test_set.items())
        print(f"{name:<10} {metrics[name]:.4f}   ({per_set})")
    print("Confusion matrix [rows=true REAL,FAKE; cols=pred REAL,FAKE]:")
    print(metrics["confusion_matrix"])

    MODELS_DIR.mkdir(exist_ok=True)
    out_path = MODELS_DIR / f"{filename}.pkl"
    # lzma keeps random_forest.pkl (300 trees) at ~43 MB, under GitHub's 50 MB
    # warning (zlib level 3 gave 53 MB for 200 trees); joblib.load detects the
    # format itself
    joblib.dump(pipeline, out_path, compress=("lzma", 6))
    print(f"Saved {out_path}")

    save_metrics(
        key,
        {
            "display_name": display_name,
            "file": out_path.name,
            "classifier": type(classifier).__name__,
            "training_data": ["ISOT"] + (["WELFake (non-ISOT)"] if "external" in splits else []),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "training_seconds": train_seconds,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__,
            **metrics,
            "by_test_set": by_test_set,
        },
        data,
    )

    return pipeline, metrics
