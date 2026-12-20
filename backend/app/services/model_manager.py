"""Loads the trained models from ml_models/.

Each .pkl is a full sklearn Pipeline, so it carries the exact vectorizer
fitted on its own training split (no shared/mismatched vectorizer).
The BiLSTM and DistilBERT are optional: each loads only if PyTorch (and, for
DistilBERT, transformers) is installed and its trained weights exist (see
services/lstm_model.py and services/transformer_model.py).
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

# Optional neural models (requirements-dl.txt): what they need, for the
# message when it is missing.
OPTIONAL_MODELS = {
    "bilstm": "PyTorch is not installed",
    "distilbert": "PyTorch and transformers are not installed",
}

# Canonical model order (also the order of /compare results).
MODEL_NAMES = (*MODEL_FILES, *OPTIONAL_MODELS)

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

    for name, missing in OPTIONAL_MODELS.items():
        _load_optional(name, missing)
    logger.info("Loaded models: %s", sorted(MODELS))


def load_optional_model(name):
    """Load one of OPTIONAL_MODELS; raises ImportError without PyTorch and
    FileNotFoundError without trained weights."""
    if name == "bilstm":
        from app.services.lstm_model import LstmClassifier as classifier
    else:
        from app.services.transformer_model import TransformerClassifier as classifier
    return classifier.load()


def _load_optional(name, missing):
    try:
        MODELS[name] = load_optional_model(name)
    except ImportError:
        LOAD_ERRORS[name] = f"{missing} (pip install -r requirements-dl.txt)"
    except FileNotFoundError as exc:
        LOAD_ERRORS[name] = str(exc)
    except Exception as exc:  # broken weights must not stop the API
        LOAD_ERRORS[name] = f"{type(exc).__name__}: {exc}"
        logger.error("Could not load %s: %s", name, exc)


def get_model(name):
    model = MODELS.get(name)
    if model is None:
        reason = LOAD_ERRORS.get(name, "not loaded")
        raise ModelUnavailableError(f"Model '{name}' is unavailable ({reason}).")
    return model


METRICS_FILE = MODELS_DIR / "metrics.json"
CROSS_DATASET_FILE = MODELS_DIR / "cross_dataset.json"
SIGNIFICANCE_FILE = MODELS_DIR / "significance.json"
TRUTH_EVAL_FILE = MODELS_DIR / "truth_eval.json"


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


def read_truth_eval():
    """Results of train/truth_eval.py (LIAR), or None if it has not been run.
    It holds statement counts and scores, never statement texts."""
    return _read_json(TRUTH_EVAL_FILE)
