"""How sure are the test-set results? Intervals, significance and calibration.

Run from backend/ after training (~20 min, most of it text cleaning; DistilBERT
needs ~2 min on the GTX 1660, the BiLSTM less):
    python -m train.significance            # -> ml_models/significance.json
    python -m train.significance --cache    # also keep the per-article results in
                                            # .cache/; later --cache runs reuse them

Trains nothing and changes no model file. It loads the data with the same
cleaning and split as train.common, scores every saved model on the test
splits and stops unless the confusion matrices equal those in metrics.json,
so every number here belongs to the test sets the other results use.
"combined" is the ISOT test split plus the WELFake test split. FAKE is the
positive class and a prediction is FAKE when P(FAKE) >= 0.5, as in training.

1. Confidence intervals: 95% percentile bootstrap for accuracy and F1, 1,000
   resamples with seed 42. Every model is scored on the same resamples, and
   the combined set is resampled within each dataset, so every resample keeps
   the real mix of ISOT and WELFake articles.
2. McNemar's exact test for every pair of models on each test set: among the
   articles exactly one of the two models gets right, is the split between
   them more uneven than chance (two-sided binomial test, p = 0.5)? The
   p-values are Holm-corrected over all the tests together, and "significant"
   means a corrected p below 0.05. Each pair also gets the accuracy
   difference with its bootstrap interval (same resamples).
3. Calibration: expected calibration error (confidence = probability of the
   predicted class, 10 equal-width bins over [0, 1]), reliability-diagram data
   (10 equal-width bins of P(FAKE): mean P(FAKE) against the share that is
   really FAKE), and the errors made with a confidence of 90% or more.
4. Subsets: accuracy and F1 without the test articles that have a
   near-duplicate among the training articles of either dataset (TF-IDF
   cosine >= 0.9) and without those whose normalised title also occurs
   there.
"""

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

from app.services.model_manager import MODEL_FILES, OPTIONAL_MODELS, load_optional_model
from train.bias_report import max_train_similarity
from train.common import (
    BASE_DIR,
    FAKE_LABEL,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    load_training_data,
    split_dataset,
)
from train.external import _normalise_title

RESULTS_PATH = MODELS_DIR / "significance.json"
CACHE_PATH = BASE_DIR / ".cache" / "significance_inputs.npz"

DATASETS = ("isot", "external")
TEST_SETS = (*DATASETS, "combined")
RESAMPLES = 1000
SEED = RANDOM_STATE
ALPHA = 0.05
BINS = 10
CONFIDENT = 0.9
NEAR_DUPLICATE = 0.9
SUBSETS = ("all", "without_near_duplicates", "without_title_overlaps", "without_either")


def _r(value, digits=6):
    return round(float(value), digits)


# ---------------------------------------------------------------- statistics


def accuracy_f1(y, pred):
    """Accuracy and F1 of the FAKE class (label 1) for 0/1 arrays."""
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    true_positives = int((y & pred).sum())
    wrong = int((y != pred).sum())  # false positives + false negatives
    accuracy = 1 - wrong / len(y)
    f1 = 2 * true_positives / (2 * true_positives + wrong) if true_positives or wrong else 0.0
    return accuracy, f1


def bootstrap_indices(sizes, resamples=RESAMPLES, seed=SEED):
    """Row indices of every resample, shape (resamples, n), for each test set.

    sizes is {name: n}. "combined" is the sets concatenated in the order
    given; it reuses their resamples, so it is resampled within each set."""
    rng = np.random.default_rng(seed)
    out, parts, offset = {}, [], 0
    for name, n in sizes.items():
        out[name] = rng.integers(0, n, size=(resamples, n))
        parts.append(out[name] + offset)
        offset += n
    out["combined"] = np.concatenate(parts, axis=1)
    return out


def metric_samples(y, pred, idx):
    """Accuracy and F1 on every resample (idx from bootstrap_indices)."""
    y_b = np.asarray(y).astype(bool)[idx]
    pred_b = np.asarray(pred).astype(bool)[idx]
    wrong = (y_b != pred_b).sum(axis=1)
    true_positives = (y_b & pred_b).sum(axis=1)
    accuracy = 1 - wrong / idx.shape[1]
    f1 = 2 * true_positives / np.maximum(2 * true_positives + wrong, 1)
    return accuracy, f1


def interval(estimate, samples):
    """The estimate on the real test set and the 95% percentile interval."""
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"estimate": _r(estimate), "low": _r(low), "high": _r(high)}


def mcnemar_exact(a_only, b_only):
    """Two-sided exact McNemar p-value: a binomial test (p = 0.5) on the
    articles only model A gets right (a_only) vs only model B (b_only)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1))
    return min(1.0, 2 * tail / 2**n)  # exact integers; tiny values round to 0.0


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p_values, kind="stable")):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted.tolist()


def _confidence(p_fake):
    """Probability of the predicted class, max(P(FAKE), P(REAL))."""
    return np.where(p_fake >= 0.5, p_fake, 1 - p_fake)


def _bin(values, bins):
    return np.minimum((values * bins).astype(int), bins - 1)


def expected_calibration_error(p_fake, y, bins=BINS):
    """Top-label ECE: in each confidence bin, |accuracy - mean confidence|,
    weighted by the share of articles in the bin."""
    p_fake, y = np.asarray(p_fake, dtype=float), np.asarray(y).astype(bool)
    confidence = _confidence(p_fake)
    correct = (p_fake >= 0.5) == y
    which = _bin(confidence, bins)
    return float(sum(
        (which == b).mean() * abs(correct[which == b].mean() - confidence[which == b].mean())
        for b in np.unique(which)
    ))


def reliability_bins(p_fake, y, bins=BINS):
    """Reliability-diagram data: per P(FAKE) bin, the mean P(FAKE) and the
    share of articles that are really FAKE (None for an empty bin)."""
    p_fake, y = np.asarray(p_fake, dtype=float), np.asarray(y, dtype=float)
    which = _bin(p_fake, bins)
    out = []
    for b in range(bins):
        mask = which == b
        n = int(mask.sum())
        out.append({
            "low": round(b / bins, 2),
            "high": round((b + 1) / bins, 2),
            "articles": n,
            "mean_predicted": _r(p_fake[mask].mean()) if n else None,
            "observed_fake": _r(y[mask].mean()) if n else None,
        })
    return out


def confident_errors(p_fake, y, threshold=CONFIDENT):
    """Errors made with a confidence of at least `threshold`."""
    p_fake, y = np.asarray(p_fake, dtype=float), np.asarray(y).astype(bool)
    wrong = (p_fake >= 0.5) != y
    confident = _confidence(p_fake) >= threshold
    confident_wrong = int((wrong & confident).sum())
    return {
        "errors": int(wrong.sum()),
        "confident_errors": confident_wrong,
        "share_of_errors": _r(confident_wrong / wrong.sum()) if wrong.any() else None,
        "confident_predictions": int(confident.sum()),
        "accuracy_when_confident": (_r(1 - confident_wrong / confident.sum())
                                    if confident.any() else None),
    }


def normalised_titles(titles):
    return pd.Series(titles, dtype=object).fillna("").map(_normalise_title).to_numpy()


def title_overlap(train_titles, test_titles):
    """True for each test title whose normalised form is also a training
    title. Empty titles never match."""
    seen = set(normalised_titles(train_titles)) - {""}
    return np.array([t in seen for t in normalised_titles(test_titles)], dtype=bool)


def _fingerprint(texts, labels):
    """SHA-256 of the test split (labels and cleaned texts, in order)."""
    digest = hashlib.sha256()
    for text, label in zip(texts, labels):
        digest.update(f"{int(label)}\t{text}\n".encode("utf-8"))
    return digest.hexdigest()


# ------------------------------------------------------- per-article inputs


def load_models():
    """({name: model}, {name: reason}) for the TF-IDF pipelines and the
    optional neural models (BiLSTM, DistilBERT)."""
    models = {name: joblib.load(MODELS_DIR / filename) for name, filename in MODEL_FILES.items()}
    unavailable = {}
    for name in OPTIONAL_MODELS:
        try:
            models[name] = load_optional_model(name)
        except Exception as exc:  # torch or weights missing: evaluate the others
            print(f"{name} not evaluated:", type(exc).__name__, exc)
            unavailable[name] = type(exc).__name__
    return models, unavailable


def collect():
    """Every model's P(FAKE) for every test article, plus the labels,
    near-duplicate similarity and title overlap of each article."""
    data = load_training_data()
    if data["external"] is None:
        raise SystemExit("Needs the external set: python -m data.download_welfake")
    models, unavailable = load_models()
    splits = {name: split_dataset(data[name]) for name in DATASETS}

    # Models train on both datasets' train splits, so compare with all of them.
    train_texts = pd.concat([splits[n][0] for n in DATASETS])
    test_texts = pd.concat([splits[n][1] for n in DATASETS])
    train_titles = pd.concat([data[n]["title"].loc[splits[n][0].index] for n in DATASETS])
    start = time.perf_counter()
    similarity = max_train_similarity(train_texts, test_texts)
    print(f"Near-duplicate search: {time.perf_counter() - start:.0f}s")

    inputs = {"sets": {}, "p_fake": {key: {} for key in models}, "unavailable": unavailable}
    offset = 0
    for name in DATASETS:
        df = data[name]
        _, X_test, _, y_test = splits[name]
        n = len(X_test)
        inputs["sets"][name] = {
            "y": y_test.to_numpy().astype(int),
            "similarity": similarity[offset:offset + n],
            "title_overlap": title_overlap(train_titles, df["title"].loc[X_test.index]),
            "sha256": _fingerprint(X_test, y_test),
        }
        offset += n
        for key, model in models.items():
            X = (df["transformer_text"].loc[X_test.index]
                 if getattr(model, "input_kind", "text") in ("sequence", "transformer") else X_test)
            start = time.perf_counter()
            fake_column = list(model.classes_).index(FAKE_LABEL)
            inputs["p_fake"][key][name] = np.asarray(model.predict_proba(X))[:, fake_column]
            print(f"{name:<8} {key:<14} scored in {time.perf_counter() - start:.1f}s")
    return inputs


def save_inputs(inputs, path=CACHE_PATH):
    arrays = {"unavailable": np.array(json.dumps(inputs["unavailable"]))}
    for name, values in inputs["sets"].items():
        for field, value in values.items():
            arrays[f"set__{name}__{field}"] = np.asarray(value)
    for key, by_set in inputs["p_fake"].items():
        for name, value in by_set.items():
            arrays[f"p__{key}__{name}"] = np.asarray(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_inputs(path=CACHE_PATH):
    inputs = {"sets": {}, "p_fake": {}, "unavailable": {}}
    with np.load(path, allow_pickle=False) as arrays:
        for name in arrays.files:
            kind, *rest = name.split("__")
            if kind == "set":
                value = arrays[name]
                inputs["sets"].setdefault(rest[0], {})[rest[1]] = (
                    str(value) if value.ndim == 0 else value)
            elif kind == "p":
                inputs["p_fake"].setdefault(rest[0], {})[rest[1]] = arrays[name]
        inputs["unavailable"] = json.loads(str(arrays["unavailable"]))
    return inputs


# ------------------------------------------------------------------ analysis


def _with_combined(inputs):
    sets = {name: dict(inputs["sets"][name]) for name in DATASETS}
    sets["combined"] = {
        field: np.concatenate([sets[name][field] for name in DATASETS])
        for field in ("y", "similarity", "title_overlap")
    }
    p_fake = {
        key: {**{name: by_set[name] for name in DATASETS},
              "combined": np.concatenate([by_set[name] for name in DATASETS])}
        for key, by_set in inputs["p_fake"].items()
    }
    return sets, p_fake


def _subset_masks(values):
    near = values["similarity"] >= NEAR_DUPLICATE
    title = values["title_overlap"].astype(bool)
    return {
        "all": np.ones(len(values["y"]), dtype=bool),
        "without_near_duplicates": ~near,
        "without_title_overlaps": ~title,
        "without_either": ~(near | title),
    }


def _confusion_matrix(y, pred):
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return [[int((~y & ~pred).sum()), int((~y & pred).sum())],
            [int((y & ~pred).sum()), int((y & pred).sum())]]


def compare_with_metrics(sets, p_fake, metrics):
    """Recomputed confusion matrices, accuracy and F1 against metrics.json."""
    mismatches, compared, largest = [], 0, 0.0
    for key, by_set in p_fake.items():
        entry = (metrics or {}).get("models", {}).get(key)
        if entry is None:
            mismatches.append(f"{key}: not in metrics.json")
            continue
        for name in TEST_SETS:
            reference = entry if name == "combined" else entry.get("by_test_set", {}).get(name)
            if reference is None:
                mismatches.append(f"{key}/{name}: not in metrics.json")
                continue
            y, pred = sets[name]["y"], by_set[name] >= 0.5
            accuracy, f1 = accuracy_f1(y, pred)
            largest = max(largest, abs(accuracy - reference["accuracy"]),
                          abs(f1 - reference["f1"]))
            if _confusion_matrix(y, pred) != reference["confusion_matrix"]:
                mismatches.append(f"{key}/{name}: confusion matrix differs")
            compared += 1
    return {"compared": compared, "max_abs_difference": float(largest), "mismatches": mismatches}


def analyse(inputs, metrics=None):
    """The significance.json report for collect()'s per-article inputs."""
    sets, p_fake = _with_combined(inputs)
    models = list(p_fake)
    pred = {key: {name: p >= 0.5 for name, p in by_set.items()} for key, by_set in p_fake.items()}
    idx = bootstrap_indices({name: len(sets[name]["y"]) for name in DATASETS})

    intervals, accuracy_samples = {}, {}
    for key in models:
        intervals[key] = {}
        for name in TEST_SETS:
            y = sets[name]["y"]
            accuracy, f1 = accuracy_f1(y, pred[key][name])
            accuracy_b, f1_b = metric_samples(y, pred[key][name], idx[name])
            accuracy_samples[key, name] = accuracy_b
            intervals[key][name] = {"accuracy": interval(accuracy, accuracy_b),
                                    "f1": interval(f1, f1_b)}

    tests = []
    for name in TEST_SETS:
        y = sets[name]["y"].astype(bool)
        for a, b in combinations(models, 2):
            right_a, right_b = pred[a][name] == y, pred[b][name] == y
            a_only, b_only = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
            difference = accuracy_samples[a, name] - accuracy_samples[b, name]
            tests.append({
                "test_set": name, "a": a, "b": b,
                "a_only_correct": a_only, "b_only_correct": b_only,
                "accuracy_difference": interval((a_only - b_only) / len(y), difference),
                "p_value": mcnemar_exact(a_only, b_only),
            })
    for test, adjusted in zip(tests, holm([t["p_value"] for t in tests])):
        test["p_value"] = float(f"{test['p_value']:.6g}")
        test["p_holm"] = float(f"{adjusted:.6g}")
        test["significant"] = adjusted < ALPHA

    calibration, subsets = {}, {}
    masks = {name: _subset_masks(sets[name]) for name in TEST_SETS}
    for key in models:
        calibration[key], subsets[key] = {}, {}
        for name in TEST_SETS:
            y, p = sets[name]["y"], p_fake[key][name]
            calibration[key][name] = {
                "ece": _r(expected_calibration_error(p, y)),
                **confident_errors(p, y),
                "reliability": reliability_bins(p, y),
            }
            subsets[key][name] = {}
            for subset, mask in masks[name].items():
                if not mask.any():
                    subsets[key][name][subset] = {"accuracy": None, "f1": None}
                    continue
                accuracy, f1 = accuracy_f1(y[mask], pred[key][name][mask])
                subsets[key][name][subset] = {"accuracy": _r(accuracy), "f1": _r(f1)}

    test_sets = {}
    for name in TEST_SETS:
        values = sets[name]
        test_sets[name] = {
            "articles": int(len(values["y"])),
            "fake": int(values["y"].sum()),
            "near_duplicates": int((values["similarity"] >= NEAR_DUPLICATE).sum()),
            "title_overlaps": int(values["title_overlap"].sum()),
            "kept": {subset: int(mask.sum()) for subset, mask in masks[name].items()},
        }
        if "sha256" in values:
            test_sets[name]["sha256"] = values["sha256"]

    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "positive_class": "FAKE",
            "decision_threshold": 0.5,
            "bootstrap": {
                "resamples": RESAMPLES,
                "seed": SEED,
                "interval": "95% percentile",
                "combined": "resampled within each dataset",
            },
            "mcnemar": {
                "test": "exact two-sided binomial test on the articles only one model gets right",
                "correction": "Holm over all tests",
                "tests": len(tests),
                "alpha": ALPHA,
            },
            "calibration": {
                "ece": f"confidence of the predicted class, {BINS} equal-width bins over [0, 1]",
                "reliability": f"{BINS} equal-width bins of P(FAKE)",
                "confident_threshold": CONFIDENT,
            },
            "subsets": {
                "near_duplicate": (f"TF-IDF cosine >= {NEAR_DUPLICATE} to a training article "
                                   "of either dataset (vectorizer fitted on the training "
                                   "articles: min_df=2, max_features=100000)"),
                "title_overlap": ("normalised title (lowercase, runs of other characters "
                                  "as one space) equal to a training article's; empty "
                                  "titles never match"),
            },
        },
        "models": models,
        "unavailable": inputs["unavailable"],
        "test_sets": test_sets,
        "intervals": intervals,
        "mcnemar": tests,
        "calibration": calibration,
        "subsets": subsets,
        "checks": {"metrics_json": compare_with_metrics(sets, p_fake, metrics)}
        if metrics is not None else {},
    }


def _print_summary(report):
    for key, by_set in report["intervals"].items():
        print(key, "  ".join(
            f"{name} {v['accuracy']['estimate']:.4f} [{v['accuracy']['low']:.4f}, "
            f"{v['accuracy']['high']:.4f}]" for name, v in by_set.items()))
    for test in report["mcnemar"]:
        print(f"{test['test_set']:<9} {test['a']:<14} {test['b']:<14} "
              f"{test['a_only_correct']:>5} {test['b_only_correct']:>5}  "
              f"p_holm {test['p_holm']:.3g}{'  *' if test['significant'] else ''}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bootstrap intervals, McNemar tests "
                                     "and calibration -> ml_models/significance.json")
    parser.add_argument("--cache", action="store_true",
                        help=f"reuse the per-article results in {CACHE_PATH.relative_to(BASE_DIR)} "
                             "if present, else compute and store them there")
    args = parser.parse_args(argv)

    if args.cache and CACHE_PATH.exists():
        print(f"Using cached per-article results from {CACHE_PATH}")
        inputs = load_inputs()
    else:
        inputs = collect()
        if args.cache:
            save_inputs(inputs)
            print(f"Cached per-article results in {CACHE_PATH}")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    report = analyse(inputs, metrics)
    check = report["checks"]["metrics_json"]
    if check["mismatches"]:
        raise SystemExit("The test-set results do not match metrics.json, so the test "
                         "split or the models changed (with --cache: delete the cache): "
                         + "; ".join(check["mismatches"]))
    _print_summary(report)
    RESULTS_PATH.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
