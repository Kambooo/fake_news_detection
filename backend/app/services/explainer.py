"""Per-article TF-IDF explanations.

These show which terms of the article pushed the model's decision, i.e.
statistical patterns learned from the training data. They are NOT a factual
verification of the article.

- Linear models (Logistic Regression, calibrated LinearSVC): contribution of a
  term = its TF-IDF value in the article x the model coefficient. Positive
  pushes towards FAKE, negative towards REAL. For CalibratedClassifierCV the
  coefficients of the per-fold LinearSVCs are averaged.
- Complement Naive Bayes: also linear in the TF-IDF values (its class score
  is TF-IDF x per-class log weights), so the weight of a term is the
  difference of its FAKE and REAL log weights; averaged over the
  calibration folds like the SVM.
- Random Forest: has no signed per-term effect, so terms are ranked by
  TF-IDF value x global feature importance, without a direction.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV

FAKE_LABEL = 1
TOP_N = 10

_weights_cache = {}


def _estimator_weights(estimator):
    """Per-term weights pointing towards classes_[1], or None if not linear."""
    if hasattr(estimator, "coef_"):  # LogisticRegression, LinearSVC
        return np.ravel(estimator.coef_)
    if hasattr(estimator, "feature_log_prob_"):  # Naive Bayes
        log_prob = estimator.feature_log_prob_
        return log_prob[1] - log_prob[0]
    return None


def _linear_weights(clf):
    """Weight vector oriented so that positive = towards FAKE, or None."""
    if isinstance(clf, CalibratedClassifierCV):
        weights = [_estimator_weights(cc.estimator) for cc in clf.calibrated_classifiers_]
        if any(w is None for w in weights):
            return None
        coef = np.mean(weights, axis=0)
    else:
        coef = _estimator_weights(clf)
        if coef is None:
            return None

    return coef if list(clf.classes_)[1] == FAKE_LABEL else -coef


def _model_weights(pipeline):
    if not hasattr(pipeline, "named_steps"):  # BiLSTM, DistilBERT: no per-term weights
        return (None, None)
    key = id(pipeline)
    if key not in _weights_cache:
        clf = pipeline.named_steps["clf"]
        linear = _linear_weights(clf)
        if linear is not None:
            _weights_cache[key] = ("linear_contribution", linear)
        elif hasattr(clf, "feature_importances_"):
            _weights_cache[key] = (
                "importance_weighted",
                np.asarray(clf.feature_importances_),
            )
        else:
            _weights_cache[key] = (None, None)
    return _weights_cache[key]


def explain(pipeline, cleaned_text, top_n=TOP_N):
    """Return {method, directional, terms: [{term, weight, direction}]} or None."""
    method, weights = _model_weights(pipeline)
    if method is None:
        return None

    tfidf = pipeline.named_steps["tfidf"]
    row = tfidf.transform([cleaned_text]).tocsr()
    indices, values = row.indices, row.data
    if len(indices) == 0:
        return {"method": method, "directional": method == "linear_contribution",
                "terms": []}

    vocabulary = tfidf.get_feature_names_out()
    scores = values * weights[indices]

    terms = []
    if method == "linear_contribution":
        order = np.argsort(scores)
        fake_idx = [i for i in order[::-1][:top_n] if scores[i] > 0]
        real_idx = [i for i in order[:top_n] if scores[i] < 0]
        for i in fake_idx:
            terms.append({"term": vocabulary[indices[i]],
                          "weight": round(float(scores[i]), 5),
                          "direction": "FAKE"})
        for i in real_idx:
            terms.append({"term": vocabulary[indices[i]],
                          "weight": round(float(scores[i]), 5),
                          "direction": "REAL"})
    else:
        for i in np.argsort(scores)[::-1][:top_n]:
            if scores[i] <= 0:
                break
            terms.append({"term": vocabulary[indices[i]],
                          "weight": round(float(scores[i]), 6),
                          "direction": None})

    return {
        "method": method,
        "directional": method == "linear_contribution",
        "terms": terms,
    }


def top_features(pipeline, top_n=20):
    """The terms a model weights most overall, independent of any article.

    Linear models: the largest positive (FAKE) and negative (REAL) weights.
    Random Forest: the largest feature importances, without direction.
    """
    method, weights = _model_weights(pipeline)
    if method is None:
        return None

    vocabulary = pipeline.named_steps["tfidf"].get_feature_names_out()

    def entries(indices):
        return [{"term": vocabulary[i], "weight": round(float(weights[i]), 6)} for i in indices]

    if method == "linear_contribution":
        order = np.argsort(weights)
        fake = [i for i in order[::-1][:top_n] if weights[i] > 0]
        real = [i for i in order[:top_n] if weights[i] < 0]
        return {
            "method": method,
            "directional": True,
            "fake_terms": entries(fake),
            "real_terms": entries(real),
            "terms": [],
        }

    order = [i for i in np.argsort(weights)[::-1][:top_n] if weights[i] > 0]
    return {
        "method": method,
        "directional": False,
        "fake_terms": [],
        "real_terms": [],
        "terms": entries(order),
    }
