"""The casual probe (train/casual_probe.py): its texts and its results file,
with a fake NLI model and fake evidence (no models, no network)."""

import json

from app.services import text_profile
from app.services.claims import config
from app.services.claims.extract import extract_claims
from app.services.claims.retrieve import Evidence
from app.services.claims.verify import SUPPORTED, ClaimChecker, Thresholds
from tests.claim_fakes import FakeNli, FakeRetriever
from train import casual_probe as cp


def extracted(text):
    return {"claims": [{"checked": c.checked, "verdict": SUPPORTED} for c in extract_claims(text).claims]}


def test_every_text_is_profiled_as_its_style_and_its_key_claim_is_checked():
    cases = cp.cases()
    assert len(cases) == 4 * len(cp.FACTS) == 32
    for case in cases:
        assert 20 <= len(case["text"]) <= 50_000  # what /predict accepts
        expected = "news" if case["style"] == "wire" else "conversational"
        assert text_profile.profile(case["text"])["kind"] == expected, case["id"]
        assert cp.key_claim(case, extracted(case["text"])) is not None, case["id"]


def test_outcome():
    true, false = {"true": True}, {"true": False}
    assert cp.outcome(true, None) == "not_extracted"
    assert cp.outcome(true, {"verdict": "NOT_ENOUGH_EVIDENCE"}) == "undecided"
    assert cp.outcome(true, {"verdict": "SUPPORTED"}) == "right"
    assert cp.outcome(false, {"verdict": "SUPPORTED"}) == "wrong"
    assert cp.outcome(false, {"verdict": "CONTRADICTED"}) == "right"
    assert cp.outcome(true, {"verdict": "CONTRADICTED"}) == "wrong"


def test_run_scores_both_styles_and_casual_texts_with_and_without_informal(tmp_path):
    claim = "Mount Everest is the highest mountain on Earth."
    passage = "Mount Everest is Earth's highest mountain above sea level."
    evidence = [Evidence("wikipedia", "Mount Everest", "https://en.wikipedia.org/wiki/Mount_Everest",
                         passage, 0.8)]
    checker = ClaimChecker(FakeNli({(passage, claim): (0.95, 0.03, 0.02)}),
                           FakeRetriever({claim: evidence}),
                           thresholds=Thresholds(0.5, 0.7, 0.5), budget_s=60)

    def score(text, models):
        return {"logistic": 0.9 if "lol" in text else 0.1}

    path = tmp_path / "casual_probe.json"
    report = cp.run(path, checker=checker, settings={"device": "test"}, models=["logistic"], score=score)

    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert config.INFORMAL is True  # switched back after the runs without it
    rows = {r["id"]: r for r in report["cases"]}
    assert rows["everest/wire/true"]["claim_check"]["outcome"] == "right"
    assert rows["everest/casual/true"]["claim_check"]["outcome"] == "right"
    assert rows["everest/casual/true"]["claim_check"]["informal"] is True
    # without the informal handling the casual Everest claim is not extracted
    assert rows["everest/casual/true"]["claim_check_without_informal"]["outcome"] == "not_extracted"
    assert "claim_check_without_informal" not in rows["everest/wire/true"]
    summary = report["summary"]
    assert set(summary) == {"wire_true", "wire_false", "casual_true", "casual_false"}
    assert summary["wire_true"]["claim_check"]["right"] == 1
    assert sum(summary["casual_true"]["claim_check"].values()) == 8
    assert summary["wire_true"]["style_fake_verdicts"] == {"logistic": 0}
