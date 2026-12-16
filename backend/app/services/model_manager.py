"""Loads the trained models from ml_models/.

Each .pkl is a full sklearn Pipeline, so it carries the exact vectorizer
fitted on its own training split (no shared/mismatched vectorizer).
DistilBERT is optional: it loads only if PyTorch/transformers are installed
and its fine-tuned weights exist (see services/transformer_model.py).
"""

import json
import logging

import joblib

from app.config import MODELS_DIR

logger = logging.getLogger(__name__)

MODEL_FILES = {
    "logistic": "logistic_regression.pkl",
    "svm": "svm.pkl",
    "random_forest": "random_forest.pkl",
    "naive_bayes": "naive_bayes.pkl",
}

TRANSFORMER_MODELS = ("distilbert",)

# Canonical model order (also the order of /compare results).
MODEL_NAMES = (*MODEL_FILES, *TRANSFORMER_MODELS)

MODELS = {}
LOAD_ERRORS = {}


class ModelUnavailableError(RuntimeError):
    pass


def load_models():
    from app.services import explainer

    MODELS.clear()
    LOAD_ERRORS.clear()
    explainer._weights_cache.clear()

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

    _load_transformer()
    logger.info("Loaded models: %s", sorted(MODELS))


def _load_transformer():
    try:
        from app.services.transformer_model import TransformerClassifier

        MODELS["distilbert"] = TransformerClassifier.load()
    except ImportError:
        LOAD_ERRORS["distilbert"] = (
            "PyTorch and transformers are not installed "
            "(pip install -r requirements-dl.txt)"
        )
    except FileNotFoundError as exc:
        LOAD_ERRORS["distilbert"] = str(exc)
    except Exception as exc:  # broken weights must not stop the API
        LOAD_ERRORS["distilbert"] = f"{type(exc).__name__}: {exc}"
        logger.error("Could not load DistilBERT: %s", exc)


def get_model(name):
    model = MODELS.get(name)
    if model is None:
        reason = LOAD_ERRORS.get(name, "not loaded")
        raise ModelUnavailableError(f"Model '{name}' is unavailable ({reason}).")
    return model


METRICS_FILE = MODELS_DIR / "metrics.json"
CROSS_DATASET_FILE = MODELS_DIR / "cross_dataset.json"
SIGNIFICANCE_FILE = MODELS_DIR / "significance.json"


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.error("Could not read %s: %s", path, exc)
        return None


def read_metrics():
    """Test-set metrics written by train/common.py, or None if missing/invalid."""
    return _read_json(METRICS_FILE)


def read_cross_dataset():
    """Results of train/cross_dataset.py, or None if it has not been run."""
    return _read_json(CROSS_DATASET_FILE)


def read_significance():
    """Results of train/significance.py, or None if it has not been run."""
    return _read_json(SIGNIFICANCE_FILE)
