"""LIAR loading (train/liar.py) and the style models' evaluation on it
(train/truth_eval.py), on small hand-made files: no dataset, models or torch."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

from app.services.preprocessing import clean_text
from train import liar, truth_eval


def write_liar(directory, rows_by_split):
    """LIAR's TSV layout: 14 tab-separated columns, no header, no quoting."""
    for split in liar.SPLITS:
        lines = [
            "\t".join([f"{split}{i}.json", rating, statement, "subject", "speaker", "job",
                       "state", "party", "0", "0", "0", "0", "0", "a speech"])
            for i, (rating, statement) in enumerate(rows_by_split[split])
        ]
        (directory / f"{split}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_liar_keeps_quotes_and_adds_the_split(tmp_path):
    write_liar(tmp_path, {
        "train": [("false", 'He said "we will win" in every state.')],
        "valid": [("true", "The unemployment rate fell to 4.9 percent in January.")],
        "test": [("pants-fire", 'Says the "Obamacare" law creates death panels.')],
    })
    df = liar.read_liar(tmp_path)
    assert list(df.columns) == ["id", "rating", "statement", "split"]
    assert df["split"].tolist() == ["train", "valid", "test"]
    assert df["statement"].tolist()[0] == 'He said "we will win" in every state.'
    assert df["id"].tolist()[2] == "test0.json"


def test_read_liar_rejects_unknown_ratings_and_missing_files(tmp_path):
    write_liar(tmp_path, {split: [("sort-of-true", "The tax went up last year.")]
                          for split in liar.SPLITS})
    with pytest.raises(ValueError, match="sort-of-true"):
        liar.read_liar(tmp_path)
    with pytest.raises(SystemExit, match="download_liar"):
        liar.read_liar(tmp_path / "missing")


def test_binary_labels_leave_half_true_out_of_the_five_label_mapping():
    ratings = list(liar.RATINGS)  # most truthful first
    assert liar.binary_labels(ratings, "five_labels").tolist() == [0, 0, liar.LEFT_OUT, 1, 1, 1]
    assert liar.binary_labels(ratings, "six_labels").tolist() == [0, 0, 0, 1, 1, 1]


def test_contained_in_needs_the_whole_statement_word_for_word():
    articles = ["senate passed bill raise minimum wage dollars hour last week",
                "governor signed budget cuts schools"]
    statements = [
        "passed bill raise minimum wage dollars",           # inside the first article
        "passed bill raise minimum wage euros",             # one word differs
        "governor signed budget cuts schools",              # 5 words: too short to check
        "bill raise minimum wage dollars hour last week",   # inside, longer
        "ate passed bill raise minimum wage",               # "ate" is not "senate"
    ]
    assert liar.contained_in(statements, articles).tolist() == [True, False, False, True, False]
    assert liar.contained_in(statements, articles, min_tokens=5).tolist()[2]


def test_load_liar_drops_empty_conflicting_repeated_and_training_statements(tmp_path):
    write_liar(tmp_path, {
        "train": [
            ("false", "The governor raised taxes on every family in the state."),
            ("true", "The governor raised taxes on every family in the state!"),  # same cleaned text
            ("true", "Wind farms produce a fifth of the electricity in Iowa."),
            ("true", "Wind farms produce a fifth of the electricity in Iowa."),   # repeat
        ],
        "valid": [("half-true", "2016 2017"),  # nothing left after cleaning
                  ("mostly-true", "Crime in the city fell by half over ten years.")],
        "test": [("pants-fire", "Says the moon landing was filmed in a studio in Nevada.")],
    })
    crime = clean_text("Crime in the city fell by half over ten years.")
    moon = clean_text("Says the moon landing was filmed in a studio in Nevada.")
    df = liar.load_liar([crime, f"report {moon} spread online"], directory=tmp_path)
    assert df["statement"].tolist() == ["Wind farms produce a fifth of the electricity in Iowa."]
    assert df.attrs["stats"] == {
        "raw_statements": 7,
        "empty_dropped": 1,
        "conflicting_dropped": 2,
        "duplicates_dropped": 1,
        "in_training_data": {"same_text": 1, "inside_an_article": 1},
        "statements": 1,
        "by_rating": {"true": 1, "mostly-true": 0, "half-true": 0, "barely-true": 0,
                      "false": 0, "pants-fire": 0},
        "shorter_than_20_characters": 0,
    }
    without_check = liar.load_liar(directory=tmp_path)
    assert len(without_check) == 3
    assert "in_training_data" not in without_check.attrs["stats"]


@pytest.mark.parametrize("statement, claim", [
    ("Says the Annies List group supports abortions.", "The Annies List group supports abortions."),
    ("Says that Obama was born in Kenya.", "Obama was born in Kenya."),
    ("says, the tax rose.", "The tax rose."),
    ("Sayside Park has three pools.", "Sayside Park has three pools."),
    ("The economy grew.", "The economy grew."),
])
def test_claim_text_drops_politifacts_says_prefix(statement, claim):
    assert liar.claim_text(statement) == claim


class FakeModel:
    """Scores "fake" texts 0.8 and others 0.3, and remembers its input."""

    classes_ = np.array([0, 1])

    def __init__(self, input_kind=None):
        if input_kind:
            self.input_kind = input_kind
        self.seen = None

    def predict_proba(self, texts):
        self.seen = list(texts)
        p_fake = np.array([0.8 if "fake" in t else 0.3 for t in self.seen])
        return np.column_stack([1 - p_fake, p_fake])


def test_score_models_gives_the_neural_models_the_lightly_cleaned_text():
    df = pd.DataFrame({"text": ["clean fake", "clean real"],
                       "transformer_text": ["Light fake", "Light real"]})
    tfidf, neural = FakeModel(), FakeModel("transformer")
    p_fake = truth_eval.score_models({"logistic": tfidf, "distilbert": neural}, df)
    assert tfidf.seen == ["clean fake", "clean real"]
    assert neural.seen == ["Light fake", "Light real"]
    assert p_fake["logistic"].tolist() == [0.8, 0.3]


def test_binary_metrics_match_sklearn_with_intervals_around_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p_fake = np.clip(0.3 * y + 0.7 * rng.random(300), 0, 1)
    metrics = truth_eval.binary_metrics(y, p_fake, truth_eval.resample_indices(300, resamples=50))
    pred = (p_fake >= 0.5).astype(int)
    assert metrics["accuracy"] == pytest.approx(accuracy_score(y, pred), abs=1e-6)
    assert metrics["f1"] == pytest.approx(f1_score(y, pred), abs=1e-6)
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(y, p_fake), abs=1e-6)
    assert metrics["brier"] == pytest.approx(brier_score_loss(y, p_fake), abs=1e-6)
    assert metrics["share_predicted_real"] == pytest.approx((pred == 0).mean(), abs=1e-6)
    assert np.array(metrics["confusion_matrix"]).sum() == 300
    for name in ("accuracy", "f1", "roc_auc"):
        bounds = metrics["intervals"][name]
        assert bounds["low"] <= bounds["estimate"] <= bounds["high"]


def test_baseline_needs_no_model():
    assert truth_eval.baseline(np.array([1, 1, 1, 0])) == {
        "majority_class": "FAKE",
        "majority_accuracy": 0.75,
        "always_fake_f1": pytest.approx(6 / 7, abs=1e-6),
        "base_rate_brier": 0.1875,
    }


def test_evaluate_scores_each_mapping_and_each_rating():
    ratings = np.array(list(liar.RATINGS) * 2)
    p_fake = np.array([0.1, 0.2, 0.5, 0.6, 0.7, 0.9] * 2)  # half-true at 0.5 is predicted FAKE
    mappings, models = truth_eval.evaluate(ratings, {"logistic": p_fake})
    assert mappings["five_labels"] | {"baseline": None} == {
        "FAKE": ["barely-true", "false", "pants-fire"], "REAL": ["true", "mostly-true"],
        "left_out": ["half-true"], "statements": 10, "fake": 6, "real": 4, "baseline": None,
    }
    assert mappings["six_labels"]["left_out"] == []
    assert mappings["six_labels"]["statements"] == 12
    assert models["logistic"]["five_labels"]["accuracy"] == 1.0
    assert models["logistic"]["six_labels"]["accuracy"] == pytest.approx(10 / 12, abs=1e-6)
    assert models["logistic"]["by_rating"]["pants-fire"] == {
        "statements": 2, "mean_p_fake": 0.9, "share_predicted_fake": 1.0,
    }
