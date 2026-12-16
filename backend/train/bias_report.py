"""What do the models actually learn? Dataset confounds and shortcut probes.

Run from backend/ (after training; ~15 min, most of it text cleaning):
    python -m train.bias_report           # -> ml_models/bias_report.json

Trains no served model and changes no model file. It reports:

1. ISOT metadata by label: subject category and publication year. In ISOT every
   REAL article comes from Reuters and every FAKE one from other sites, so these
   columns show how far "label" also means "publisher" and "period".
2. Shortcut probes: 5-fold cross-validated logistic regressions (throwaway, not
   saved) that see only part of each article, after the same boilerplate
   removal as the served models:
     - stopwords only: function words ("the", "said" is not one), no topic words
     - six surface counts: length, "!", "?", ALL-CAPS words, digits, quote marks
     - dataset of origin: ISOT vs external, from the TF-IDF text
   High accuracy without content words means style alone separates the classes.
   The TF-IDF vectorizers are part of each probe's pipeline, so their
   vocabulary and weights are fitted on the training folds only.
3. Near-duplicates: for each test article, the highest TF-IDF cosine similarity
   to any training article of the same dataset, and the served models' accuracy
   on near-duplicates vs the rest.
"""

import json
import re
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from app.services.model_manager import MODEL_FILES
from app.services.preprocessing import STOP_WORDS
from train.common import (
    DATA_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    _isot_cleaned,
    load_training_data,
    split_dataset,
)

RESULTS_PATH = MODELS_DIR / "bias_report.json"
NEAR_DUPLICATE_THRESHOLDS = (0.8, 0.9, 0.95)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
WORD = re.compile(r"[a-z']+")


def _isot_metadata(isot):
    """Subject and year of each deduplicated ISOT article.

    _isot_cleaned() keeps the CSV row order (Fake.csv, then True.csv), and
    load_dataset() keeps the first occurrence of each cleaned text, so the
    first row per text carries the right metadata."""
    meta = pd.concat([pd.read_csv(DATA_DIR / "Fake.csv", usecols=["subject", "date"]),
                      pd.read_csv(DATA_DIR / "True.csv", usecols=["subject", "date"])],
                     ignore_index=True)
    cleaned = _isot_cleaned()
    meta["text"] = cleaned["text"].values
    meta = meta.drop_duplicates(subset="text").set_index("text")
    out = meta.loc[isot["text"]].reset_index(drop=True)
    out["year"] = pd.to_datetime(out["date"].str.strip(), errors="coerce",
                                 format="mixed").dt.year
    return out


def _crosstab(values, labels):
    table = pd.crosstab(values, labels)
    return {str(k): {"real": int(row.get(0, 0)), "fake": int(row.get(1, 0))}
            for k, row in table.iterrows()}


def _cv_accuracy(model, X, y):
    scores = cross_val_score(model, X, y, cv=CV)
    return {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}


def _tfidf_probe(**vectorizer_args):
    return make_pipeline(TfidfVectorizer(**vectorizer_args), LogisticRegression(max_iter=2000))


def _stopwords_only(texts):
    return texts.str.lower().apply(
        lambda t: " ".join(w for w in WORD.findall(t) if w in STOP_WORDS))


def _surface_counts(texts):
    return np.log1p(pd.DataFrame({
        "length": texts.str.len(),
        "exclamations": texts.str.count("!"),
        "questions": texts.str.count(r"\?"),
        "caps_words": texts.str.count(r"\b[A-Z]{3,}\b"),
        "digits": texts.str.count(r"\d"),
        "quotes": texts.str.count("[\"“”]"),
    }))


def _probes(data):
    out = {}
    for name, df in data.items():
        y = df["label"].values
        out[name] = {
            "articles": int(len(df)),
            "majority_baseline": round(float(max(y.mean(), 1 - y.mean())), 4),
            "stopwords_only": _cv_accuracy(
                _tfidf_probe(ngram_range=(1, 2), min_df=2),
                _stopwords_only(df["transformer_text"]).to_numpy(), y),
            # Counts need no fitting, so a plain logistic regression is enough.
            "surface_counts": _cv_accuracy(
                LogisticRegression(max_iter=2000), _surface_counts(df["transformer_text"]), y),
        }
        print(name, out[name])
    both = pd.concat([data["isot"]["text"], data["external"]["text"]]).to_numpy()
    origin = np.r_[np.zeros(len(data["isot"])), np.ones(len(data["external"]))]
    out["dataset_of_origin"] = {
        "articles": int(len(both)),
        "majority_baseline": round(float(max(origin.mean(), 1 - origin.mean())), 4),
        "accuracy": _cv_accuracy(_tfidf_probe(min_df=2, max_features=50000), both, origin),
    }
    print("dataset_of_origin", out["dataset_of_origin"])
    return out


def _predictors():
    models = {key: joblib.load(MODELS_DIR / name) for key, name in MODEL_FILES.items()}
    try:
        from app.services.transformer_model import TransformerClassifier
        models["distilbert"] = TransformerClassifier.load()
    except Exception as exc:  # torch or weights missing: TF-IDF models only
        print("DistilBERT not evaluated:", type(exc).__name__, exc)
    return models


def max_train_similarity(train_texts, test_texts):
    """For each test text, the highest TF-IDF cosine similarity to any training text."""
    vec = TfidfVectorizer(min_df=2, max_features=100000)
    train_m, test_m = vec.fit_transform(train_texts), vec.transform(test_texts)
    best = np.zeros(test_m.shape[0])
    for i in range(0, test_m.shape[0], 500):
        best[i:i + 500] = (test_m[i:i + 500] @ train_m.T).max(axis=1).toarray().ravel()
    return best


def _near_duplicates(data, models):
    out = {}
    for name, df in data.items():
        X_train, X_test, _, y_test = split_dataset(df)
        best = max_train_similarity(X_train, X_test)

        correct = {}
        for key, model in models.items():
            X = df["transformer_text"].loc[X_test.index] if getattr(
                model, "input_kind", "text") == "transformer" else X_test
            fake_col = list(model.classes_).index(1)
            correct[key] = (model.predict_proba(X)[:, fake_col] >= 0.5) == y_test.values

        out[name] = {"test_articles": int(len(X_test))}
        for threshold in NEAR_DUPLICATE_THRESHOLDS:
            near = best >= threshold
            out[name][f"cosine_ge_{threshold}"] = {
                "articles": int(near.sum()),
                "share": round(float(near.mean()), 4),
                "accuracy_near": {k: round(float(c[near].mean()), 4) for k, c in correct.items()}
                if near.any() else None,
                "accuracy_rest": {k: round(float(c[~near].mean()), 4) for k, c in correct.items()},
            }
        print(name, out[name]["cosine_ge_0.9"])
    return out


def main():
    data = load_training_data()
    if data["external"] is None:
        raise SystemExit("Needs the external set: python -m data.download_welfake")
    meta = _isot_metadata(data["isot"])
    labels = data["isot"]["label"].values
    report = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "isot_subject_by_label": _crosstab(meta["subject"], labels),
        "isot_year_by_label": _crosstab(meta["year"].fillna(-1).astype(int)
                                        .astype(str).replace("-1", "unknown"), labels),
        "probes": _probes(data),
        "near_duplicates": _near_duplicates(data, _predictors()),
    }
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
