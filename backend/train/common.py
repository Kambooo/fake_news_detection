"""Shared data loading, splitting, training and evaluation for all models.

Every model is trained on the same deduplicated, stratified train split and
saved as a single sklearn Pipeline (TF-IDF + classifier), so the vectorizer
used at inference is always the one fitted on that model's training data.
"""

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.services.preprocessing import clean_text

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "ml_models"

RANDOM_STATE = 42
TEST_SIZE = 0.2

FAKE_LABEL = 1
REAL_LABEL = 0


def load_dataset():
    """Load, clean and deduplicate Fake.csv + True.csv."""
    fake = pd.read_csv(DATA_DIR / "Fake.csv")
    real = pd.read_csv(DATA_DIR / "True.csv")

    fake["label"] = FAKE_LABEL
    real["label"] = REAL_LABEL

    df = pd.concat([fake, real], ignore_index=True)
    raw_count = len(df)

    df["text"] = df["text"].fillna("").astype(str).apply(clean_text)

    # Drop articles with no usable text after cleaning.
    df = df[df["text"].str.strip() != ""]
    empty_dropped = raw_count - len(df)

    # Drop texts that appear with both labels (ambiguous), then exact duplicates.
    label_counts = df.groupby("text")["label"].nunique()
    conflicting = label_counts[label_counts > 1].index
    df = df[~df["text"].isin(conflicting)]

    before_dedup = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)

    print(
        f"Loaded {raw_count} articles: dropped {empty_dropped} empty, "
        f"{len(conflicting)} conflicting texts, "
        f"{before_dedup - len(df)} duplicates -> {len(df)} unique "
        f"({(df['label'] == FAKE_LABEL).sum()} fake, "
        f"{(df['label'] == REAL_LABEL).sum()} real)"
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


def train_and_save(name, classifier, df=None):
    """Fit TF-IDF + classifier on the train split, evaluate on the test split,
    and save the pipeline to ml_models/<name>.pkl."""
    if df is None:
        df = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(df)

    pipeline = Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", classifier),
    ])

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    predictions = pipeline.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, pos_label=FAKE_LABEL),
        "recall": recall_score(y_test, predictions, pos_label=FAKE_LABEL),
        "f1": f1_score(y_test, predictions, pos_label=FAKE_LABEL),
    }

    print(f"\n===== {name} =====")
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  "
          f"Training time: {train_seconds:.1f}s")
    for key, value in metrics.items():
        print(f"{key.capitalize():<10} {value:.4f}")
    print("Confusion matrix [rows=true REAL,FAKE; cols=pred REAL,FAKE]:")
    print(confusion_matrix(y_test, predictions, labels=[REAL_LABEL, FAKE_LABEL]))

    MODELS_DIR.mkdir(exist_ok=True)
    out_path = MODELS_DIR / f"{name}.pkl"
    joblib.dump(pipeline, out_path, compress=3)  # keeps random_forest.pkl under GitHub's 100 MB limit
    print(f"Saved {out_path}")

    return pipeline, metrics
