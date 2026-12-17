"""The defence demo (train/demo.py): its articles and its results file, with a
fake NLI model and fake evidence (no models, no network)."""

import json

from app.services.claims.extract import extract_claims
from app.services.claims.retrieve import Evidence
from app.services.claims.verify import (
    CONTRADICTED,
    NOT_ENOUGH_EVIDENCE,
    SUPPORTED,
    ClaimChecker,
    Thresholds,
)
from tests.claim_fakes import FakeNli, FakeRetriever
from train import demo, robustness
from train import eval_claims as ev

CASES = {c["id"]: c for c in demo.DEMO_CASES}


def test_demo_articles_are_valid_and_their_key_claims_are_extracted():
    assert list(CASES) == [f"D{i}" for i in range(1, 8)]
    for case in demo.DEMO_CASES:
        assert 20 <= len(case["text"].strip()) <= 50_000  # what /predict accepts
        assert case["label"] and case["shows"]
        if case["key_claim"] is None:
            continue
        assert case["text"].count(case["key_claim"]) == 1
        claims = extract_claims(case["text"]).claims
        result = {"claims": [{"checked": c.checked, "verdict": SUPPORTED} for c in claims]}
        assert ev.key_claim_verdict(case, result) == SUPPORTED, case["id"]


def test_demo_reuses_evaluated_cases_and_pairs_a_negation():
    real_fact = {c["id"]: c for c in ev.REAL_FACT_CASES}
    assert CASES["D1"]["text"] == real_fact["R1T"]["text"]
    assert CASES["D2"]["text"] == real_fact["R1F"]["text"]
    assert CASES["D4"]["text"] == next(c["text"] for c in robustness.CASES if c["id"] == "B1")
    true, negated = CASES["D6"], CASES["D7"]
    assert negated["key_claim"] == true["key_claim"].replace(" is an ", " is not an ")
    assert (true["text"].replace(true["key_claim"], "KEY")
            == negated["text"].replace(negated["key_claim"], "KEY"))


class FakeCache:
    stored = 3  # requests the run sent


def test_run_writes_both_signals_for_every_article(tmp_path):
    atlantic = "The Amazon flows into the Atlantic Ocean."
    pacific = "The Amazon flows into the Pacific Ocean."
    passage = "The Amazon River empties into the Atlantic Ocean."
    evidence = [Evidence("wikipedia", "Amazon River", "https://en.wikipedia.org/wiki/Amazon_River",
                         passage, 0.8)]
    retriever = FakeRetriever({atlantic: evidence, pacific: evidence})
    nli = FakeNli({(passage, atlantic): (0.95, 0.03, 0.02), (passage, pacific): (0.01, 0.02, 0.97)})
    checker = ClaimChecker(nli, retriever, thresholds=Thresholds(0.5, 0.7, 0.5), budget_s=60)

    def score(text, models):
        return {"logistic": 0.9 if "WOW" in text else 0.1, "svm": 0.5}

    path = tmp_path / "demo.json"
    report = demo.run(path, checker=checker, cache=FakeCache(), settings={"device": "test"},
                      models=["logistic", "svm"], score=score)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == report
    assert saved["note"] == demo.NOTE
    assert (saved["requests"], saved["settings"], saved["models"]) == (3, {"device": "test"},
                                                                      ["logistic", "svm"])
    assert saved["versions"]["nli_model"] == "fake-nli"
    rows = {row["id"]: row for row in saved["cases"]}
    assert list(rows) == list(CASES)
    assert rows["D1"]["key_verdict"] == SUPPORTED
    assert rows["D2"]["key_verdict"] == CONTRADICTED
    assert rows["D5"]["key_verdict"] == NOT_ENOUGH_EVIDENCE  # nothing retrieved for it here
    assert rows["D4"]["key_claim"] is None and rows["D4"]["key_verdict"] is None
    assert rows["D1"]["style"] == {"logistic": {"fake_probability": 0.1, "verdict": "REAL"},
                                   "svm": {"fake_probability": 0.5, "verdict": "FAKE"}}  # from 0.5
    assert rows["D3"]["style"]["logistic"]["verdict"] == "FAKE"
    d1 = rows["D1"]["claim_check"]
    assert (d1["supported"], d1["contradicted"], d1["not_checked"]) == (1, 0, 0)
    assert d1["claims_checked"] == len(d1["claims"]) == d1["supported"] + d1["not_enough_evidence"]
    assert isinstance(d1["seconds"], float)
    assert rows["D6"]["text"] == CASES["D6"]["text"]
