"""The downloaded claim-check models. Skipped without PyTorch or the models
(python -m data.download_claim_models), as in CI."""

import importlib.util

import numpy as np
import pytest

from app.config import MODELS_DIR
from app.services.claims import config
from app.services.claims.verify import CONTRADICTED, SUPPORTED, Thresholds, passage_stance

TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))
MODELS_AVAILABLE = TORCH and (config.NLI_DIR / "config.json").exists() and (
    config.EMBEDDER_DIR / "config.json"
).exists()

pytestmark = pytest.mark.skipif(not MODELS_AVAILABLE, reason="claim-check models not downloaded")

PASSAGE = "The vaccine was found to be safe and effective in clinical trials involving 40,000 people."


@pytest.fixture(scope="module", params=["nli", "nli_xsmall"])
def nli(request):
    """The served NLI model, and the small one (python -m data.download_claim_models --xsmall)."""
    from app.services.claims.nli import NliModel

    path = MODELS_DIR / request.param
    if not (path / "config.json").exists():
        pytest.skip(f"ml_models/{request.param} not downloaded")
    return NliModel.load(path)


def test_label_order_comes_from_the_config(nli):
    labels = [nli.model.config.id2label[i].lower() for i in nli.order]
    assert labels == ["entailment", "neutral", "contradiction"]


def test_negation_pair_gives_opposite_stances(nli):
    """The plan's check: the same evidence, "X is safe" and "X is not safe"."""
    probabilities = nli.score([(PASSAGE, "The vaccine is safe."), (PASSAGE, "The vaccine is not safe.")])
    assert probabilities.shape == (2, 3)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-4)
    thresholds = Thresholds()
    assert passage_stance(probabilities[0][0], probabilities[0][2], thresholds)[0] == SUPPORTED
    assert passage_stance(probabilities[1][0], probabilities[1][2], thresholds)[0] == CONTRADICTED


def test_embedder_ranks_the_relevant_passage_first():
    from app.services.claims.nli import Embedder

    vectors = Embedder.load().encode([
        "Paris is the capital of Germany.",
        "Berlin is the capital and largest city of Germany.",
        "Bananas are rich in potassium.",
    ])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    similarities = vectors[1:] @ vectors[0]
    assert similarities[0] > config.T_RELEVANCE > similarities[1]
