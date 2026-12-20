"""The hyperparameter search (train/tune.py), on tiny synthetic data, and the
values it chose in the training scripts."""

import json

import numpy as np
import pandas as pd
import pytest

from train import train_logistic, train_naive_bayes, train_random_forest, tune
from train.common import make_vectorizer


def test_validation_split_holds_out_the_neural_scripts_share_stratified():
    from train import train_distilbert, train_lstm

    assert tune.VALIDATION_SHARE == train_lstm.VALIDATION_SHARE == train_distilbert.VALIDATION_SHARE
    X = pd.Series([f"article {i}" for i in range(200)], index=range(1000, 1200))
    y = pd.Series([int(i % 4 == 0) for i in range(200)], index=X.index)  # a quarter FAKE
    X_fit, X_val, y_fit, y_val = tune.validation_split(X, y)
    assert (len(X_fit), len(X_val)) == (180, 20)
    assert set(X_fit.index).isdisjoint(X_val.index)
    assert int(y_val.sum()) == 5
    assert X_val.index.equals(tune.validation_split(X, y)[1].index)  # fixed seed


def _same(a, b):
    # Nested estimators are compared through their own "estimator__..." parameters.
    return hasattr(a, "get_params") or a == b


@pytest.mark.parametrize("key", list(tune.SEARCH))
def test_a_candidate_is_the_training_script_classifier_with_only_the_searched_values_changed(key):
    module, grid = tune.SEARCH[key]
    base = module.build_classifier().get_params()
    assert all(base[name] in values for name, values in grid.items())
    for params in tune.candidate_params(grid):
        changed = tune.build_candidate(module, params).get_params()
        assert {name for name in base if not _same(base[name], changed[name])} <= set(grid)
        assert all(changed[name] == value for name, value in params.items())


def test_candidate_params_cover_the_grid_in_order():
    grid = {"n_estimators": [100, 200], "max_depth": [None, 50]}
    assert tune.candidate_params(grid) == [
        {"n_estimators": 100, "max_depth": None}, {"n_estimators": 100, "max_depth": 50},
        {"n_estimators": 200, "max_depth": None}, {"n_estimators": 200, "max_depth": 50},
    ]


def tiny_split():
    """120 short texts whose words mostly, not always, follow the label."""
    rng = np.random.default_rng(0)
    fake_words = ["shocking", "secret", "exposed", "hoax", "truth"]
    real_words = ["said", "minister", "statement", "officials", "spokesman"]
    shared = ["the", "today", "people", "city", "week"]
    texts, labels = [], []
    for i in range(120):
        label = i % 2
        own, other = (fake_words, real_words) if label else (real_words, fake_words)
        words = [*rng.choice(own, 4), *rng.choice(shared, 4), *rng.choice(other, 1 + i % 3)]
        texts.append(" ".join(words))
        labels.append(label)
    X_fit, X_val, y_fit, y_val = tune.validation_split(pd.Series(texts), pd.Series(labels))
    vectorizer = make_vectorizer()
    return vectorizer.fit_transform(X_fit), y_fit, vectorizer.transform(X_val), y_val


def test_search_scores_every_candidate_and_chooses_the_lowest_brier():
    models = {
        "logistic": (train_logistic, {"alpha": [100, 0.1]}),
        "naive_bayes": (train_naive_bayes, {"estimator__alpha": [0.1, 1]}),
    }
    results = tune.search(*tiny_split(), models=models)
    for key, result in results.items():
        rows = result["candidates"]
        assert [row["params"] for row in rows] == tune.candidate_params(models[key][1])
        assert result["chosen"] == min(rows, key=lambda row: row["brier"])["params"]
        assert result["in_training_script"] == {
            name: models[key][0].build_classifier().get_params()[name] for name in models[key][1]}
        for row in rows:
            assert 0 <= row["brier"] <= 1 and 0 <= row["accuracy"] <= 1 and row["log_loss"] > 0
            assert "estimated_file_mb" not in row
    assert results["naive_bayes"]["classifier"] == "CalibratedClassifierCV(ComplementNB)"


def test_forest_candidates_report_their_size():
    models = {"random_forest": (train_random_forest, {"n_estimators": [5], "max_depth": [None, 2]})}
    rows = tune.search(*tiny_split(), models=models, size_factor=2.0)["random_forest"]["candidates"]
    unlimited, shallow = rows
    assert shallow["nodes"] <= 5 * 7 < unlimited["nodes"]  # a depth-2 tree has at most 7 nodes
    assert shallow["estimated_file_mb"] == round(shallow["nodes"] * tune.BYTES_PER_NODE * 2 / 1e6, 1)


def test_choose_skips_forests_over_the_size_limit_and_breaks_ties_by_order():
    rows = [
        {"params": {"n_estimators": 300}, "brier": 0.05, "estimated_file_mb": 60.0},
        {"params": {"n_estimators": 200}, "brier": 0.06, "estimated_file_mb": 40.0},
        {"params": {"n_estimators": 100}, "brier": 0.07, "estimated_file_mb": 20.0},
    ]
    assert tune.choose(rows) == 1
    assert tune.choose(rows, max_mb=100) == 0
    assert tune.choose([{"params": {"C": 1}, "brier": 0.1}, {"params": {"C": 2}, "brier": 0.1}]) == 0
    with pytest.raises(ValueError):
        tune.choose(rows, max_mb=10)


def test_training_scripts_use_the_values_chosen_in_tuning_json():
    report = json.loads(tune.TUNING_PATH.read_text(encoding="utf-8"))
    assert list(report["models"]) == list(tune.SEARCH)
    for key, result in report["models"].items():
        module, grid = tune.SEARCH[key]
        assert result["grid"] == grid
        assert result["chosen"] == result["candidates"][tune.choose(result["candidates"])]["params"]
        params = module.build_classifier().get_params()
        assert {name: params[name] for name in grid} == result["chosen"], key
