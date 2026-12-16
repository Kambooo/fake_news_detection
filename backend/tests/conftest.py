"""Shared fixtures. Tests run against a throwaway SQLite database, never the
PostgreSQL database from .env, and use the trained models in ml_models/."""

import importlib.util
import os
import tempfile
from pathlib import Path

# Must be set before anything imports app.config (it reads the env at import).
_DB_DIR = tempfile.mkdtemp(prefix="fnd-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_DB_DIR, 'test.db').as_posix()}"
os.environ["CORS_ORIGINS"] = "http://localhost:5173"
# Never load the NLI model for the shared app; tests that need the claim
# check install fakes (tests/claim_fakes.py).
os.environ["CLAIM_CHECK_ENABLED"] = "0"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database.db import SessionLocal  # noqa: E402
from app.database.models import Prediction  # noqa: E402
from app.main import app  # noqa: E402
from app.services.lstm_model import LSTM_DIR, WEIGHTS_FILE  # noqa: E402
from app.services.transformer_model import TRANSFORMER_DIR  # noqa: E402

CLASSICAL_MODELS = ["logistic", "svm", "random_forest", "naive_bayes"]
# The neural models are optional (PyTorch + trained weights); CI runs without them.
BILSTM_AVAILABLE = (LSTM_DIR / WEIGHTS_FILE).exists() and bool(importlib.util.find_spec("torch"))
DISTILBERT_AVAILABLE = (TRANSFORMER_DIR / "config.json").exists() and all(
    importlib.util.find_spec(m) for m in ("torch", "transformers")
)
_OPTIONAL = {"bilstm": BILSTM_AVAILABLE, "distilbert": DISTILBERT_AVAILABLE}
SERVED_MODELS = CLASSICAL_MODELS + [m for m, available in _OPTIONAL.items() if available]
UNAVAILABLE_MODELS = [m for m, available in _OPTIONAL.items() if not available]

# A real ISOT-style article: long enough and full of in-vocabulary words.
REAL_STYLE = (
    "The Senate voted on Tuesday to approve the spending bill, sending the "
    "measure to the House of Representatives, where Republican leaders said "
    "they expected it to pass before the end of the week. The White House "
    "said in a statement that the president would sign the legislation."
)
FAKE_STYLE = (
    "WOW! You won't believe what Hillary just did. This is absolutely "
    "insane and the liberal media is hiding it from you. Watch the video "
    "and share it with everyone before they delete it! Americans are sick "
    "and tired of these lies."
)


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:  # runs the lifespan: loads models, creates tables
        yield test_client


@pytest.fixture(autouse=True)
def empty_db(client):
    """Every test starts with an empty predictions table."""
    db = SessionLocal()
    db.query(Prediction).delete()
    db.commit()
    db.close()
    yield


@pytest.fixture
def db_session():
    db = SessionLocal()
    yield db
    db.close()
