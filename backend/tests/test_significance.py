"""train/significance.py: the statistics on small, hand-checkable inputs."""

import json
from itertools import combinations

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from train import significance as sig


def test_accuracy_f1_match_sklearn():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    accuracy, f1 = sig.accuracy_f1(y, pred)
    assert accuracy == pytest.approx(accuracy_score(y, pred))
    assert f1 == pytest.approx(f1_score(y, pred, pos_label=1))


def test_holm_adjusts_in_input_order():
    assert sig.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert sig.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1


def test_mcnemar_exact_binomial():
    # 2 * P(X <= 2) for X ~ Binomial(12, 0.5) = 2 * (1 + 12 + 66) / 4096
    assert sig.mcnemar_exact(10, 2) == pytest.approx(158 / 4096)
    assert sig.mcnemar_exact(2, 10) == sig.mcnemar_exact(10, 2)
    assert sig.mcnemar_exact(5, 5) == 1.0
    assert sig.mcnemar_exact(0, 0) == 1.0


def test_mcnemar_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for a, b in [(10, 2), (30, 45), (120, 80), (0, 9)]:
        expected = stats.binomtest(min(a, b), a + b, 0.5).pvalue
        assert sig.mcnemar_exact(a, b) == pytest.approx(expected)


def test_expected_calibration_error():
    # all four at confidence 0.9, three of them right: |0.75 - 0.9|
    assert sig.expected_calibration_error([0.9, 0.9, 0.1, 0.1], [1, 0, 0, 0]) == pytest.approx(0.15)
    # predicted 0.5 and right half the time: perfectly calibrated
    assert sig.expected_calibration_error([0.5, 0.5], [1, 0]) == pytest.approx(0.0)


def test_reliability_bins():
    bins = sig.reliability_bins([0.05, 0.15, 0.17, 1.0], [0, 1, 0, 1])
    assert len(bins) == 10
    assert sum(b["articles"] for b in bins) == 4
    assert bins[1] == {"low": 0.1, "high": 0.2, "articles": 2,
                       "mean_predicted": 0.16, "observed_fake": 0.5}
    assert bins[9]["articles"] == 1  # P(FAKE) = 1.0 falls in the last bin
    assert bins[5]["mean_predicted"] is None and bins[5]["observed_fake"] is None


def test_confident_errors():
    # predictions FAKE, FAKE, REAL, REAL; confidence 0.95, 0.6, 0.92, 0.7
    result = sig.confident_errors([0.95, 0.6, 0.08, 0.3], [0, 0, 1, 0])
    assert result == {"errors": 3, "confident_errors": 2, "share_of_errors": pytest.approx(2 / 3),
                      "confident_predictions": 2, "accuracy_when_confident": 0.0}


def test_title_overlap_normalises_and_ignores_empty_titles():
    train = ["Trump Says: 'No Deal'", None, "", "Other story"]
    test = ["trump says no deal!", "", None, "A new title"]
    assert sig.title_overlap(train, test).tolist() == [True, False, False, False]


def test_bootstrap_resamples_combined_within_each_set():
    idx = sig.bootstrap_indices({"isot": 6, "external": 4}, resamples=50, seed=1)
    assert idx["isot"].shape == (50, 6) and idx["external"].shape == (50, 4)
    assert idx["combined"].shape == (50, 10)
    assert idx["combined"][:, :6].max() < 6 and idx["combined"][:, 6:].min() >= 6
    np.testing.assert_array_equal(idx["combined"][:, 6:] - 6, idx["external"])
    again = sig.bootstrap_indices({"isot": 6, "external": 4}, resamples=50, seed=1)
    np.testing.assert_array_equal(again["combined"], idx["combined"])


def test_metric_samples_and_interval():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    pred = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    identity = np.tile(np.arange(len(y)), (3, 1))  # resamples that keep every row
    accuracy, f1 = sig.metric_samples(y, pred, identity)
    np.testing.assert_allclose(accuracy, accuracy_score(y, pred))
    np.testing.assert_allclose(f1, f1_score(y, pred))
    result = sig.interval(0.75, np.linspace(0.6, 0.9, 101))
    assert result["estimate"] == 0.75 and result["low"] < 0.75 < result["high"]


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    sets, p_fake = {}, {"good": {}, "noise": {}, "worse": {}}
    for name, n in (("isot", 80), ("external", 50)):
        y = rng.integers(0, 2, n)
        sets[name] = {"y": y, "similarity": rng.random(n),
                      "title_overlap": rng.random(n) < 0.1, "sha256": f"{name}-hash"}
        p_fake["good"][name] = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.1, n), 0, 1)
        p_fake["noise"][name] = rng.random(n)
        p_fake["worse"][name] = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.25, n), 0, 1)
    return {"sets": sets, "p_fake": p_fake, "unavailable": {"distilbert": "ImportError"}}


def _metrics_for(inputs):
    """A metrics.json that agrees with the inputs."""
    sets, p_fake = sig._with_combined(inputs)
    models = {}
    for key, by_set in p_fake.items():
        def summary(name):
            y, pred = sets[name]["y"], by_set[name] >= 0.5
            accuracy, f1 = sig.accuracy_f1(y, pred)
            return {"accuracy": accuracy, "f1": f1,
                    "confusion_matrix": sig._confusion_matrix(y, pred)}
        models[key] = {**summary("combined"),
                       "by_test_set": {name: summary(name) for name in sig.DATASETS}}
    return {"models": models}


def test_analyse_report_shape():
    inputs = _inputs()
    report = sig.analyse(inputs, _metrics_for(inputs))
    json.dumps(report, allow_nan=False)  # what main() writes

    models = ["good", "noise", "worse"]
    assert report["models"] == models
    assert report["unavailable"] == {"distilbert": "ImportError"}
    assert set(report["test_sets"]) == {"isot", "external", "combined"}
    assert report["test_sets"]["combined"]["articles"] == 130
    assert report["test_sets"]["isot"]["sha256"] == "isot-hash"
    assert report["test_sets"]["combined"]["kept"]["all"] == 130

    pairs = list(combinations(models, 2))
    assert len(report["mcnemar"]) == len(pairs) * 3 == report["settings"]["mcnemar"]["tests"]
    for test in report["mcnemar"]:
        assert test["p_holm"] >= test["p_value"]
        assert test["significant"] == (test["p_holm"] < 0.05)
        difference = test["accuracy_difference"]
        assert difference["low"] <= difference["estimate"] <= difference["high"]
    good_vs_noise = next(t for t in report["mcnemar"]
                         if (t["test_set"], t["a"], t["b"]) == ("combined", "good", "noise"))
    assert good_vs_noise["significant"] and good_vs_noise["a_only_correct"] > good_vs_noise["b_only_correct"]

    for key in models:
        for name in ("isot", "external", "combined"):
            accuracy = report["intervals"][key][name]["accuracy"]
            assert accuracy["low"] <= accuracy["estimate"] <= accuracy["high"]
            calibration = report["calibration"][key][name]
            assert 0 <= calibration["ece"] <= 1
            articles = report["test_sets"][name]["articles"]
            assert sum(b["articles"] for b in calibration["reliability"]) == articles
            assert report["subsets"][key][name]["all"]["accuracy"] == accuracy["estimate"]

    check = report["checks"]["metrics_json"]
    assert check["mismatches"] == [] and check["compared"] == 9
    assert check["max_abs_difference"] < 1e-12


def test_analyse_reports_metrics_mismatches():
    inputs = _inputs()
    metrics = _metrics_for(inputs)
    metrics["models"]["good"]["by_test_set"]["isot"]["confusion_matrix"][0][0] += 1
    del metrics["models"]["worse"]
    check = sig.analyse(inputs, metrics)["checks"]["metrics_json"]
    assert check["mismatches"] == ["good/isot: confusion matrix differs",
                                   "worse: not in metrics.json"]


def test_cache_round_trip(tmp_path):
    inputs = _inputs()
    path = tmp_path / "inputs.npz"
    sig.save_inputs(inputs, path)
    loaded = sig.load_inputs(path)
    assert loaded["unavailable"] == inputs["unavailable"]
    assert loaded["sets"]["isot"]["sha256"] == "isot-hash"
    np.testing.assert_array_equal(loaded["sets"]["external"]["title_overlap"],
                                  inputs["sets"]["external"]["title_overlap"])
    np.testing.assert_array_equal(loaded["p_fake"]["worse"]["isot"], inputs["p_fake"]["worse"]["isot"])
    assert sig.analyse(loaded)["intervals"] == sig.analyse(inputs)["intervals"]
