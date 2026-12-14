"""Per-article TF-IDF explanations.

These show which terms of the article pushed the model's decision, i.e.
statistical patterns learned from the training data. They are NOT a factual
verification of the article.

- Linear models (Logistic Regression, calibrated LinearSVC): contribution of a
  term = its TF-IDF value in the article x the model coefficient. Positive
  pushes towards FAKE, negative towards REAL. For CalibratedClassifierCV the
  coefficients of the per-fold LinearSVCs are averaged.
- Random Forest: has no signed per-term effect, so terms are ranked by
  TF-IDF value x global feature importance, without a direction.
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV

FAKE_LABEL = 1
TOP_N = 10

_weights_cache = {}


def _linear_weights(clf):
    """Coefficient vector oriented so that positive = towards FAKE, or None."""
    if isinstance(clf, CalibratedClassifierCV):
        estimators = [cc.estimator for cc in clf.calibrated_classifiers_]
        if not all(hasattr(e, "coef_") for e in estimators):
            return None
        coef = np.mean([np.ravel(e.coef_) for e in estimators], axis=0)
        classes = list(clf.classes_)
    elif hasattr(clf, "coef_"):
        coef = np.ravel(clf.coef_)
        classes = list(clf.classes_)
    else:
        return None

    # For binary sklearn linear models, coef_ points towards classes_[1].
    return coef if classes[1] == FAKE_LABEL else -coef


def _model_weights(pipeline):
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
