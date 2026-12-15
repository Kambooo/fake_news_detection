import pytest

from app.services.explainer import explain
from app.services.model_manager import MODELS
from app.services.preprocessing import clean_text
from tests.conftest import FAKE_STYLE


@pytest.fixture(scope="module")
def loaded(client):  # the client fixture loads the models
    return MODELS


@pytest.mark.parametrize("name", ["logistic", "svm", "naive_bayes"])
def test_linear_models_give_signed_terms(loaded, name):
    result = explain(loaded[name], clean_text(FAKE_STYLE))
    assert result["method"] == "linear_contribution"
    assert result["directional"] is True
    assert result["terms"], "expected at least one term"
    for term in result["terms"]:
        assert term["direction"] in ("FAKE", "REAL")
        # FAKE terms push up, REAL terms push down
        assert (term["weight"] > 0) == (term["direction"] == "FAKE")


def test_random_forest_terms_have_no_direction(loaded):
    result = explain(loaded["random_forest"], clean_text(FAKE_STYLE))
    assert result["method"] == "importance_weighted"
    assert result["directional"] is False
    assert all(t["direction"] is None for t in result["terms"])


def test_out_of_vocabulary_text_gives_no_terms(loaded):
    result = explain(loaded["logistic"], "qwzxv plorptz")
    assert result["terms"] == []


# --- /explain and /models/{model}/features ---------------------------------------

def test_explain_endpoint_is_not_saved(client):
    from tests.conftest import REAL_STYLE

    body = client.post("/explain", json={"text": REAL_STYLE, "model": "svm", "top_n": 3}).json()
    assert body["model"] == "svm"
    fake = [t for t in body["explanation"]["terms"] if t["direction"] == "FAKE"]
    real = [t for t in body["explanation"]["terms"] if t["direction"] == "REAL"]
    assert len(fake) <= 3 and len(real) <= 3
    assert client.get("/history").json()["total"] == 0


def test_explain_rejects_bad_top_n(client):
    from tests.conftest import REAL_STYLE

    assert client.post("/explain", json={"text": REAL_STYLE, "top_n": 0}).status_code == 422


def test_linear_model_features_are_sorted_and_signed(client):
    body = client.get("/models/logistic/features", params={"top_n": 5}).json()
    assert body["directional"] is True and body["terms"] == []
    fake = [t["weight"] for t in body["fake_terms"]]
    real = [t["weight"] for t in body["real_terms"]]
    assert len(fake) == 5 and len(real) == 5
    assert all(w > 0 for w in fake) and fake == sorted(fake, reverse=True)
    assert all(w < 0 for w in real) and real == sorted(real)


def test_random_forest_features_are_importances(client):
    body = client.get("/models/random_forest/features").json()
    assert body["directional"] is False
    weights = [t["weight"] for t in body["terms"]]
    assert len(weights) == 20 and weights == sorted(weights, reverse=True)


def test_features_reject_unknown_model(client):
    assert client.get("/models/bert/features").status_code == 422
