"""Machine-learning tests: model loading, prediction output, explanation
correctness, evaluation metrics and the data pipeline (deduplication,
stratified split)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from app.services.explainer import _estimator_weights
from app.services.model_manager import MODEL_FILES, MODELS
from app.services.preprocessing import clean_text
from tests.conftest import FAKE_STYLE, REAL_STYLE
from train import common


@pytest.fixture(scope="module")
def loaded(client):  # the client fixture runs the lifespan, which loads the models
    return MODELS


# --- Saved models -------------------------------------------------------------

@pytest.mark.parametrize("name", list(MODEL_FILES))
def test_model_is_a_fitted_tfidf_pipeline(loaded, name):
    model = loaded[name]
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["tfidf", "clf"]
    assert list(model.classes_) == [common.REAL_LABEL, common.FAKE_LABEL]
    # The vectorizer travels with the model and is already fitted.
    assert len(model.named_steps["tfidf"].vocabulary_) > 1000


@pytest.mark.parametrize("name", list(MODEL_FILES))
def test_probabilities_are_valid_and_ordered(loaded, name):
    probabilities = loaded[name].predict_proba([clean_text(REAL_STYLE), clean_text(FAKE_STYLE)])
    assert probabilities.shape == (2, 2)
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    # The sensational text should look more FAKE than the wire-style text.
    real_fake_prob, fake_fake_prob = probabilities[:, 1]
    assert fake_fake_prob > real_fake_prob


def _fold_estimators(clf):
    if isinstance(clf, CalibratedClassifierCV):
        return [cc.estimator for cc in clf.calibrated_classifiers_]
    return [clf]


def _estimator_score_difference(estimator, X):
    """The estimator's own score for classes_[1] minus classes_[0]."""
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X) - estimator.intercept_[0]
    joint = estimator.predict_joint_log_proba(X)  # Naive Bayes
    return joint[:, 1] - joint[:, 0]


@pytest.mark.parametrize("name", ["logistic", "svm", "naive_bayes"])
def test_explanation_weights_reproduce_the_model_scores(loaded, name):
    """Sum of TF-IDF x weight must equal the model's own score, so the
    per-term explanation adds up to what the model actually computed."""
    model = loaded[name]
    X = model.named_steps["tfidf"].transform(
        [clean_text(REAL_STYLE), clean_text(FAKE_STYLE)]
    )
    for estimator in _fold_estimators(model.named_steps["clf"]):
        weights = _estimator_weights(estimator)
        expected = _estimator_score_difference(estimator, X)
        assert np.allclose(X @ weights, expected)


# --- Evaluation metrics -----------------------------------------------------------

class _FixedModel:
    """Stands in for a pipeline and returns fixed FAKE probabilities."""

    classes_ = np.array([common.REAL_LABEL, common.FAKE_LABEL])

    def __init__(self, fake_probability):
        self.fake_probability = np.asarray(fake_probability)

    def predict_proba(self, X):
        return np.column_stack([1 - self.fake_probability, self.fake_probability])


def test_evaluate_computes_metrics_by_hand():
    y_true = pd.Series([0, 0, 1, 1, 1])
    fake_probability = [0.1, 0.6, 0.8, 0.4, 0.9]  # predictions: 0 1 1 0 1
    metrics = common.evaluate(_FixedModel(fake_probability), ["a"] * 5, y_true)

    # TP = 2, FP = 1, FN = 1, TN = 1, FAKE is the positive class
    assert metrics["confusion_matrix"] == [[1, 1], [1, 2]]
    assert metrics["accuracy"] == pytest.approx(3 / 5)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    # 5 of the 6 (FAKE, REAL) pairs are ranked correctly
    assert metrics["roc_auc"] == pytest.approx(5 / 6)
    # mean of 0.1², 0.6², 0.2², 0.6², 0.1²
    assert metrics["brier"] == pytest.approx(0.156)
    assert metrics["per_class"]["REAL"]["support"] == 2
    assert metrics["per_class"]["FAKE"]["support"] == 3
    assert metrics["inference_ms_per_article"] >= 0


def test_threshold_is_half():
    metrics = common.evaluate(_FixedModel([0.5, 0.49]), ["a", "b"], pd.Series([1, 0]))
    assert metrics["accuracy"] == 1.0


# --- Data pipeline -------------------------------------------------------------

def test_load_dataset_drops_empty_conflicting_and_duplicate_articles(monkeypatch):
    raw = pd.DataFrame({
        "title": list("abcdefg"),
        "text": ["senate vote", "senate vote", "shocking video", "", "same text", "same text",
                 "budget plan"],
        "label": [0, 0, 1, 1, 0, 1, 0],
    })
    monkeypatch.setattr(common, "_isot_cleaned", lambda: raw)

    df = common.load_dataset()

    assert sorted(df["text"]) == ["budget plan", "senate vote", "shocking video"]
    assert df.attrs["stats"] == {
        "raw_articles": 7,
        "empty_dropped": 1,
        "conflicting_dropped": 1,  # "same text" has both labels: both rows go
        "duplicates_dropped": 1,
        "unique_articles": 3,
        "fake_articles": 1,
        "real_articles": 2,
    }


def test_split_is_stratified_disjoint_and_reproducible():
    df = pd.DataFrame({
        "text": [f"article {i}" for i in range(100)],
        "label": [1] * 30 + [0] * 70,
    })
    X_train, X_test, y_train, y_test = common.split_dataset(df)

    assert len(X_test) == 20
    assert y_test.sum() == 6  # 30% FAKE, like the whole set
    assert set(X_train).isdisjoint(X_test)
    assert list(common.split_dataset(df)[1]) == list(X_test)


def test_vectorizer_settings():
    vectorizer = common.make_vectorizer()
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.max_features == 50_000
    assert vectorizer.sublinear_tf is True
