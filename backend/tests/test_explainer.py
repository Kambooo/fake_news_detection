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
