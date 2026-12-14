"""Loads the trained TF-IDF + classifier pipelines from ml_models/.

Each .pkl is a full sklearn Pipeline, so it carries the exact vectorizer
fitted on its own training split (no shared/mismatched vectorizer).
"""

import logging

import joblib

from app.config import MODELS_DIR

logger = logging.getLogger(__name__)

MODEL_FILES = {
    "logistic": "logistic_regression.pkl",
    "svm": "svm.pkl",
    "random_forest": "random_forest.pkl",
}

MODELS = {}
LOAD_ERRORS = {}


class ModelUnavailableError(RuntimeError):
    pass


def load_models():
    MODELS.clear()
    LOAD_ERRORS.clear()

    for name, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        try:
            model = joblib.load(path)
            if not hasattr(model, "predict_proba"):
                raise TypeError(
                    "model has no predict_proba; retrain with "
                    "python -m train.train_all"
                )
            MODELS[name] = model
        except Exception as exc:  # keep the API up if one model is broken
            LOAD_ERRORS[name] = f"{type(exc).__name__}: {exc}"
            logger.error("Could not load model %r from %s: %s", name, path, exc)

    logger.info("Loaded models: %s", sorted(MODELS))


def get_model(name):
    model = MODELS.get(name)
    if model is None:
        reason = LOAD_ERRORS.get(name, "not loaded")
        raise ModelUnavailableError(f"Model '{name}' is unavailable ({reason}).")
    return model
