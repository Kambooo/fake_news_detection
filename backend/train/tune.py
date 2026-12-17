"""Hyperparameter search for the four TF-IDF models (Phase 7 of docs/plan/CLAIM_CHECK_PLAN.md).

Run from backend/ (needs WELFake, like train_all):

    python -m train.tune               # -> ml_models/tuning.json (~30 min on 6 CPU cores, 20 of them loading the data)
    python -m train.tune --limit 3000  # trial run on a stratified subset; saves nothing

The validation set is 10% of the combined training split (the ISOT and
external train parts), stratified, seed 42: the same call, and so the same
articles, that train_lstm.py and train_distilbert.py hold out for early
stopping and calibration. The test split is never used here. The TF-IDF
vectorizer (the served settings) is fitted once on the other 90% and shared by
every candidate. A candidate is the training script's own build_classifier()
with only the searched parameters changed. Each model's choice is the candidate
with the lowest Brier score on the validation set; accuracy, F1, ROC-AUC and
log-loss are recorded too. A forest whose saved file would exceed 50 MB
(GitHub's warning limit) is not eligible; its size is estimated from its node
count.

The chosen values are then written into the training scripts'
build_classifier() by hand, and tests/test_tune.py checks that they match
tuning.json. python -m train.train_all then retrains the served models on the
whole training split.
"""

import argparse
import itertools
import json
import time
import warnings
from datetime import datetime, timezone

import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from train import train_logistic, train_naive_bayes, train_random_forest, train_svm
from train.common import (
    FAKE_LABEL,
    MODELS_DIR,
    RANDOM_STATE,
    load_training_data,
    make_vectorizer,
    split_dataset,
)

TUNING_PATH = MODELS_DIR / "tuning.json"
VALIDATION_SHARE = 0.1  # the share train_lstm.py and train_distilbert.py hold out
CRITERION = "brier"
MAX_FILE_MB = 50  # GitHub warns about files over 50 MB
# Saved size per tree node, measured on the forest trained before tuning:
# random_forest.pkl (lzma, level 6) took 28.4 MB for 2,652,462 nodes.
BYTES_PER_NODE = 28.4e6 / 2_652_462

# API model name -> (training script, grid). Grid keys are parameter names of
# the script's build_classifier(); "estimator__" reaches the classifier inside
# CalibratedClassifierCV. Every grid contains the values used before tuning.
# scikit-learn 1.10 replaced LogisticRegression's C with alpha = 1 / C, so the
# logistic grid is C = 0.25 ... 32 written as alpha.
SEARCH = {
    "logistic": (train_logistic, {"alpha": [4, 2, 1, 0.5, 0.25, 0.125, 0.0625, 0.03125]}),
    "svm": (train_svm, {"estimator__C": [0.03, 0.1, 0.3, 1, 3]}),
    "random_forest": (train_random_forest, {"n_estimators": [100, 200, 300],
                                            "max_depth": [None, 100, 50]}),
    "naive_bayes": (train_naive_bayes, {"estimator__alpha": [0.01, 0.03, 0.1, 0.3, 1]}),
}


def training_split(data):
    """The combined training split, built as train_and_save builds it (ISOT, then external)."""
    splits = [split_dataset(df) for df in (data["isot"], data["external"]) if df is not None]
    return pd.concat([s[0] for s in splits]), pd.concat([s[2] for s in splits])


def validation_split(X_train, y_train):
    """(X_fit, X_val, y_fit, y_val): the neural scripts' hold-out (same call and seed)."""
    return train_test_split(X_train, y_train, test_size=VALIDATION_SHARE,
                            random_state=RANDOM_STATE, stratify=y_train)


def candidate_params(grid):
    """Every combination of the grid's values, in grid order."""
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*grid.values())]


def build_candidate(module, params):
    return clone(module.build_classifier()).set_params(**params)


def describe(classifier):
    inner = getattr(classifier, "estimator", None)
    name = type(classifier).__name__
    return f"{name}({type(inner).__name__})" if inner is not None else name


def scores(y_true, p_fake):
    """Validation scores of the FAKE probabilities (FAKE is the positive class)."""
    predicted = (p_fake >= 0.5).astype(int)
    return {
        "brier": brier_score_loss(y_true, p_fake, pos_label=FAKE_LABEL),
        "log_loss": log_loss(y_true, p_fake, labels=[0, 1]),
        "accuracy": accuracy_score(y_true, predicted),
        "f1": f1_score(y_true, predicted, pos_label=FAKE_LABEL),
        "roc_auc": roc_auc_score(y_true, p_fake),
    }


def evaluate_candidate(module, params, X_fit, y_fit, X_val, y_val, size_factor=1.0):
    """Fit one candidate on the fitting part and score it on the validation part.

    size_factor scales a forest's estimated file size from the fitting part
    to the whole training split the served model is trained on."""
    classifier = build_candidate(module, params)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(X_fit, y_fit)
    fit_seconds = time.perf_counter() - start
    fake_column = list(classifier.classes_).index(FAKE_LABEL)
    p_fake = classifier.predict_proba(X_val)[:, fake_column]
    row = {
        "params": params,
        **{name: round(float(value), 6) for name, value in scores(y_val, p_fake).items()},
        "fit_seconds": round(fit_seconds, 1),
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
    }
    trees = getattr(classifier, "estimators_", None)
    if trees is not None and hasattr(trees[0], "tree_"):
        nodes = sum(tree.tree_.node_count for tree in trees)
        row["nodes"] = int(nodes)
        row["estimated_file_mb"] = round(nodes * BYTES_PER_NODE * size_factor / 1e6, 1)
    return row


def choose(candidates, max_mb=MAX_FILE_MB):
    """Index of the candidate with the lowest Brier score among those whose
    estimated file size (forests only) is within max_mb; ties go to the
    earlier candidate."""
    eligible = [i for i, c in enumerate(candidates) if c.get("estimated_file_mb", 0) <= max_mb]
    if not eligible:
        raise ValueError(f"no candidate fits in {max_mb} MB")
    return min(eligible, key=lambda i: (candidates[i][CRITERION], i))


def search(X_fit, y_fit, X_val, y_val, models=None, size_factor=1.0):
    """{model key: grid, the training script's values, every candidate's scores, the choice}."""
    results = {}
    for key, (module, grid) in (models or SEARCH).items():
        print(f"\n== {module.DISPLAY_NAME}", flush=True)
        script = module.build_classifier()
        script_params = script.get_params()
        rows = []
        for params in candidate_params(grid):
            row = evaluate_candidate(module, params, X_fit, y_fit, X_val, y_val, size_factor)
            rows.append(row)
            size = f"  ~{row['estimated_file_mb']} MB" if "estimated_file_mb" in row else ""
            converged = "" if row["converged"] else "  (not converged)"
            print(f"  {params}: Brier {row['brier']:.5f}  log-loss {row['log_loss']:.4f}  "
                  f"accuracy {row['accuracy']:.4f}  F1 {row['f1']:.4f}  AUC {row['roc_auc']:.5f}  "
                  f"{row['fit_seconds']:.0f}s{size}{converged}", flush=True)
        best = choose(rows)
        results[key] = {
            "display_name": module.DISPLAY_NAME,
            "classifier": describe(script),
            "grid": grid,
            "in_training_script": {name: script_params[name] for name in grid},
            "chosen": rows[best]["params"],
            "candidates": rows,
        }
        print(f"  chosen: {rows[best]['params']}", flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int,
                        help="trial run on a stratified subset of this many training articles; "
                             "saves nothing")
    args = parser.parse_args(argv)
    started = time.perf_counter()

    data = load_training_data()
    if data["external"] is None:
        raise SystemExit("WELFake is needed (python -m data.download_welfake): "
                         "the served models train on ISOT + external.")
    X_train, y_train = training_split(data)
    training_size = len(X_train)
    if args.limit:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=args.limit, random_state=RANDOM_STATE, stratify=y_train)
    X_fit, X_val, y_fit, y_val = validation_split(X_train, y_train)

    start = time.perf_counter()
    vectorizer = make_vectorizer()
    F_fit = vectorizer.fit_transform(X_fit)
    F_val = vectorizer.transform(X_val)
    vectorizer_seconds = time.perf_counter() - start
    print(f"Fitting part {len(X_fit)}, validation {len(X_val)} "
          f"({int((y_val == FAKE_LABEL).sum())} FAKE); TF-IDF: {F_fit.shape[1]} terms "
          f"in {vectorizer_seconds:.0f}s", flush=True)

    results = search(F_fit, y_fit, F_val, y_val, size_factor=len(X_train) / len(X_fit))

    settings = vectorizer.get_params()
    report = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Hyperparameter search for the TF-IDF models (python -m train.tune) on a "
                "validation set carved from the training split; the test split was not used. "
                "The chosen values go into the training scripts, and train_all retrains the "
                "served models with them on the whole training split.",
        "sklearn_version": sklearn.__version__,
        "criterion": "lowest Brier score on the validation set",
        "validation": {
            "share_of_training_split": VALIDATION_SHARE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "same_articles_as": ["train_lstm.py", "train_distilbert.py"],
            "training_split": training_size,
            "fitting_part": len(X_fit),
            "validation": len(X_val),
            "validation_fake": int((y_val == FAKE_LABEL).sum()),
            "validation_real": int((y_val != FAKE_LABEL).sum()),
        },
        "vectorizer": {
            **{k: settings[k] for k in ("max_features", "ngram_range", "min_df", "sublinear_tf")},
            "terms": int(F_fit.shape[1]),
            "fit_seconds": round(vectorizer_seconds, 1),
        },
        "size_limit_mb": MAX_FILE_MB,
        "bytes_per_node": round(BYTES_PER_NODE, 2),
        "models": results,
        "seconds": round(time.perf_counter() - started, 1),
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.limit:
        print("\nTrial run (--limit): nothing saved.")
        return report
    TUNING_PATH.write_text(text, encoding="utf-8")
    print(f"\nSaved {TUNING_PATH}")
    return report


if __name__ == "__main__":
    main()
