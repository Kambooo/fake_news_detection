"""DistilBERT (optional model). Skipped unless PyTorch, transformers and the
fine-tuned weights in ml_models/distilbert/ are present, as in CI."""

import numpy as np
import pytest

from tests.conftest import DISTILBERT_AVAILABLE, FAKE_STYLE, REAL_STYLE

pytestmark = pytest.mark.skipif(
    not DISTILBERT_AVAILABLE, reason="DistilBERT not installed or not trained"
)


@pytest.fixture(scope="module")
def model(client):
    from app.services.model_manager import MODELS

    return MODELS["distilbert"]


def test_probabilities_are_valid(model):
    proba = model.predict_proba([REAL_STYLE, FAKE_STYLE])
    assert proba.shape == (2, 2)
    assert np.allclose(proba.sum(axis=1), 1)
    assert ((proba > 0) & (proba < 1)).all()
    assert model.temperature > 0


def test_explanation_terms_are_content_words_of_the_article(model):
    from app.services.preprocessing import STOP_WORDS, prepare_transformer_text

    text = prepare_transformer_text(FAKE_STYLE)
    explanation = model.explain(text, top_n=5)
    assert explanation["method"] == "gradient_x_input" and explanation["directional"]
    terms = explanation["terms"]
    assert terms
    for term in terms:
        assert term["term"] in text.lower()
        assert term["term"] not in STOP_WORDS
        assert (term["weight"] > 0) == (term["direction"] == "FAKE")
    assert sum(t["direction"] == "FAKE" for t in terms) <= 5


def test_api_predicts_and_explains_with_distilbert(client):
    response = client.post("/predict", json={"text": FAKE_STYLE, "model": "distilbert"})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "distilbert"
    assert body["explanation"]["method"] == "gradient_x_input"
    assert client.get("/history").json()["items"][0]["model"] == "distilbert"


def test_distilbert_has_no_global_term_weights(client):
    assert client.get("/models/distilbert/features").status_code == 404
