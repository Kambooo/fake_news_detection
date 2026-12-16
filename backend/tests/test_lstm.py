"""The BiLSTM's input (app/services/lstm_model.py), and with PyTorch installed
a tiny untrained network behind the classifier interface and the API. Needs
no trained weights, so it runs wherever torch is installed."""

import importlib.util

import numpy as np
import pytest

from app.services.lstm_model import NUM, PAD, UNK, build_vocab, encode, tokenize

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_tokenize_lowercases_keeps_apostrophes_and_merges_numbers():
    assert tokenize("The U.S. spent $1,200.50 on 3 cars; don't") == [
        "the", "u", "s", "spent", NUM, "on", NUM, "cars", "don't",
    ]


def test_vocab_keeps_frequent_words_in_a_reproducible_order():
    vocab = build_vocab([["b", "a", "b"], ["c", "a", "d"], ["b"]], max_size=10, min_count=2)
    assert vocab == [PAD, UNK, "b", "a"]  # c and d are seen once
    assert build_vocab([["x", "y"], ["y", "x"]], max_size=1, min_count=1) == [PAD, UNK, "x"]


def test_encode_maps_unknown_words_truncates_and_never_returns_nothing():
    index = {PAD: 0, UNK: 1, "a": 2, "b": 3}
    assert encode(["a", "zzz", "b", "a"], index, max_length=3) == [2, 1, 3]
    assert encode([], index, max_length=3) == [1]


@pytest.fixture
def tiny():
    if not HAS_TORCH:
        pytest.skip("PyTorch is not installed")
    import torch

    from app.services.lstm_model import LstmClassifier, build_network

    torch.manual_seed(0)
    vocab = [PAD, UNK, "senate", "vote", "shocking", "truth", "the", NUM]
    network = build_network(len(vocab), embedding_dim=8, hidden_size=4, dropout=0.3)
    return LstmClassifier(network.to("cpu"), vocab, temperature=1.5, max_length=20)


def test_probabilities_are_valid_and_padding_does_not_change_them(tiny):
    short = "Senate vote"
    long = "The shocking truth about the senate vote in 2016 " * 3
    alone = tiny.predict_proba([short])
    together = tiny.predict_proba([long, short, ""])
    assert together.shape == (3, 2)
    np.testing.assert_allclose(together.sum(axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(alone[0], together[1], rtol=1e-5, atol=1e-6)


def test_temperature_scales_the_logits(tiny):
    logits = tiny.logits(["the shocking truth"])[0]
    expected = np.exp(logits / 1.5) / np.exp(logits / 1.5).sum()
    np.testing.assert_allclose(tiny.predict_proba(["the shocking truth"])[0], expected, rtol=1e-6)


def test_explanation_skips_stopwords_numbers_and_unknown_words(tiny):
    explanation = tiny.explain("The shocking truth about the senate vote in 2016, says Zorblax.")
    assert explanation["method"] == "gradient_x_input"
    assert explanation["directional"] is True
    terms = {t["term"] for t in explanation["terms"]}
    assert terms <= {"shocking", "truth", "senate", "vote"}
    assert terms  # the known content words get scores
    for t in explanation["terms"]:
        assert (t["weight"] > 0) == (t["direction"] == "FAKE")
    # explaining leaves the network in inference mode
    assert not tiny.network.training


def test_save_and_load_give_the_same_probabilities(tiny, tmp_path):
    from app.services.lstm_model import LstmClassifier

    tiny.save(tmp_path, {"note": "test"})
    loaded = LstmClassifier.load(tmp_path, device="cpu")
    texts = ["The senate vote", "The shocking truth, 2016"]
    np.testing.assert_allclose(loaded.predict_proba(texts), tiny.predict_proba(texts), rtol=1e-6)
    assert (loaded.temperature, loaded.max_length, loaded.vocab) == (1.5, 20, tiny.vocab)


def test_load_without_weights_says_how_to_train(tmp_path):
    from app.services.lstm_model import LstmClassifier

    with pytest.raises(FileNotFoundError, match="python -m train.train_lstm"):
        LstmClassifier.load(tmp_path)


def test_api_gives_a_loaded_bilstm_lightly_cleaned_text_and_its_own_explanation(
        client, tiny, monkeypatch):
    from app.services.model_manager import MODELS
    from app.services.preprocessing import prepare_transformer_text
    from tests.conftest import REAL_STYLE

    seen = []
    predict_proba = tiny.predict_proba
    monkeypatch.setattr(tiny, "predict_proba", lambda texts: seen.extend(texts) or predict_proba(texts))
    monkeypatch.setitem(MODELS, "bilstm", tiny)

    response = client.post("/predict", json={"text": REAL_STYLE, "model": "bilstm"})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "bilstm"
    assert body["explanation"]["method"] == "gradient_x_input"
    assert seen == [prepare_transformer_text(REAL_STYLE)]
    assert client.get("/history").json()["items"][0]["model"] == "bilstm"
    assert client.get("/models/bilstm/features").status_code == 404
