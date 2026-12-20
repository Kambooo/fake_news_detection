"""/verify-claims, the saved claim checks and the /health entry.

The shared app starts with the claim check switched off (conftest.py); these
tests install a checker built from fakes, so neither PyTorch nor the network
is needed.
"""

import pytest

from app.database.models import ClaimCheck, Prediction
from app.services import claims
from app.services.claims import config
from app.services.claims.retrieve import Evidence
from app.services.claims.verify import ClaimChecker, Thresholds
from tests.claim_fakes import FakeNli, FakeRetriever
from tests.conftest import CLASSICAL_MODELS, SERVED_MODELS

ARTICLE = (
    "Paris is the capital of Germany, officials said on Monday. "
    "The Eiffel Tower in Paris was completed in 1889 for the World's Fair. "
    "I think everyone should visit it at least once."
)
CLAIM = "Paris is the capital of Germany"
PASSAGE = "Berlin is the capital and largest city of Germany."
OFF_REASON = "switched off (CLAIM_CHECK_ENABLED=0)"


@pytest.fixture(autouse=True)
def no_claim_checks(db_session):
    db_session.query(ClaimCheck).delete()
    db_session.commit()
    yield
    claims.set_checker(None, OFF_REASON)


def install(retriever=None):
    retriever = retriever or FakeRetriever({
        CLAIM: [Evidence("wikipedia", "Germany", "https://en.wikipedia.org/wiki/Germany", PASSAGE, 0.82)],
    })
    nli = FakeNli({(PASSAGE, CLAIM): (0.01, 0.03, 0.96)})
    claims.set_checker(ClaimChecker(nli, retriever, thresholds=Thresholds(0.5, 0.7, 0.5)))


def test_health_reports_the_claim_check_under_its_own_key(client):
    body = client.get("/health").json()
    assert body["claim_check"] == {
        "available": False, "reason": OFF_REASON, "nli_model": None, "embedder": None,
        "sources": None,
    }
    # The CI smoke test's check still holds: no claim-check entries among the models.
    assert sorted(body["models_loaded"]) == sorted(SERVED_MODELS)
    assert set(body["model_errors"]) <= {"bilstm", "distilbert"}
    assert set(CLASSICAL_MODELS) <= set(body["models_loaded"])


def test_health_when_available(client):
    install()
    assert client.get("/health").json()["claim_check"] == {
        "available": True, "reason": None, "nli_model": "fake-nli", "embedder": "fake-embedder",
        "sources": {"wikipedia": True, "factcheck": False},
    }


def test_unavailable_returns_503(client):
    response = client.post("/verify-claims", json={"text": ARTICLE})
    assert response.status_code == 503
    assert response.json()["detail"] == f"Claim checking is unavailable: {OFF_REASON}."


@pytest.mark.parametrize("body", [{}, {"text": "too short"}, {"text": "x" * 50_001}])
def test_validation_errors(client, body):
    install()
    assert client.post("/verify-claims", json=body).status_code == 422


def test_verify_claims_returns_and_saves_the_result(client, db_session):
    install()
    response = client.post("/verify-claims", json={"text": ARTICLE})
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["id"], int)
    assert [c["verdict"] for c in body["claims"]] == ["CONTRADICTED", "NOT_ENOUGH_EVIDENCE"]
    first = body["claims"][0]
    assert first["checked"] == CLAIM
    assert ARTICLE[first["start"]:first["end"]] == first["text"]
    assert first["evidence"][0] == {
        "source": "wikipedia", "title": "Germany", "url": "https://en.wikipedia.org/wiki/Germany",
        "text": PASSAGE, "similarity": 0.82, "entailment": 0.01, "neutral": 0.03,
        "contradiction": 0.96, "relevant": True, "stance": "CONTRADICTED", "decisive": True,
        "rating": None, "publisher": None, "claim_implies_reviewed": None, "number_check": None,
    }
    assert body["summary"]["contradicted"] == 1
    assert body["summary"]["skipped"] == {"opinion": 1}
    assert body["versions"]["nli_model"] == "fake-nli"
    assert {k: body["versions"][k] for k in ("module", "search", "cleanup", "number_check")} == {
        "module": "1.1", "search": "terms", "cleanup": True, "number_check": "show"}
    assert body["versions"]["informal"] is True and body["summary"]["informal"] is False
    assert "prediction" not in body and "FAKE" not in str(body)

    row = db_session.get(ClaimCheck, body["id"])
    assert (row.claims_checked, row.supported, row.contradicted, row.not_enough_evidence) == (2, 0, 1, 1)
    assert row.article == ARTICLE and row.nli_model == "fake-nli"
    assert row.results["claims"] == body["claims"]
    # The style models' history is untouched.
    assert db_session.query(Prediction).count() == 0


def test_every_source_failing_returns_504(client, db_session):
    install(FakeRetriever(failed={CLAIM, "The Eiffel Tower in Paris was completed in 1889 for the World's Fair."}))
    response = client.post("/verify-claims", json={"text": ARTICLE})
    assert response.status_code == 504
    assert response.json()["detail"] == (
        "Wikipedia did not answer within 10 s. No evidence could be retrieved; try again later."
    )
    assert db_session.query(ClaimCheck).count() == 0


def test_saved_checks_list_detail_and_delete(client):
    install()
    ids = [client.post("/verify-claims", json={"text": ARTICLE}).json()["id"] for _ in range(3)]

    page = client.get("/claim-checks", params={"page_size": 2}).json()
    assert (page["total"], page["pages"], page["page"], page["page_size"]) == (3, 2, 1, 2)
    assert [item["id"] for item in page["items"]] == ids[::-1][:2]  # newest first
    item = page["items"][0]
    assert item["preview"] == ARTICLE[:280]
    assert item["article_length"] == len(ARTICLE)
    assert (item["claims_checked"], item["supported"], item["contradicted"], item["not_enough_evidence"]) == (2, 0, 1, 1)

    detail = client.get(f"/claim-checks/{ids[0]}").json()
    assert detail["article"] == ARTICLE
    assert detail["id"] == ids[0]
    assert [c["verdict"] for c in detail["claims"]] == ["CONTRADICTED", "NOT_ENOUGH_EVIDENCE"]

    assert client.delete(f"/claim-checks/{ids[0]}").status_code == 204
    assert client.get(f"/claim-checks/{ids[0]}").status_code == 404
    assert client.delete(f"/claim-checks/{ids[0]}").status_code == 404
    assert client.get("/claim-checks").json()["total"] == 2


def test_empty_list(client):
    assert client.get("/claim-checks").json() == {
        "items": [], "total": 0, "page": 1, "page_size": 20, "pages": 0,
    }


@pytest.mark.parametrize("mode, verdict", [("decide", "CONTRADICTED"), ("show", "NOT_ENOUGH_EVIDENCE")])
def test_a_number_check_says_why_and_decides_only_when_set_to(client, monkeypatch, mode, verdict):
    monkeypatch.setattr(config, "NUMBER_CHECK", mode)
    claim = "Mount Everest is 6,120 metres tall"
    passage = "Its elevation of 8,848.86 m was established in 2020 by Chinese and Nepali authorities."
    install(FakeRetriever({claim: [Evidence(
        "wikipedia", "Mount Everest", "https://en.wikipedia.org/wiki/Mount_Everest", passage, 0.7)]}))
    body = client.post("/verify-claims", json={
        "text": "Mount Everest is 6,120 metres tall, the survey office said on Monday."}).json()
    first = body["claims"][0]
    assert (first["checked"], first["verdict"]) == (claim, verdict)
    evidence = first["evidence"][0]
    assert evidence["contradiction"] == 0.05  # the NLI model alone would not have decided
    decides = mode == "decide"
    assert (evidence["stance"], evidence["decisive"]) == (("CONTRADICTED", True) if decides else (None, False))
    assert evidence["number_check"] == {
        "kind": "length", "property": "height", "claim": "6,120 metres", "passage": ["8,848.86 m"],
        "decides": decides,
    }
    assert body["versions"]["number_check"] == mode


def test_checks_saved_by_version_1_0_are_read_with_its_settings(client, db_session):
    install()
    saved = client.post("/verify-claims", json={"text": ARTICLE}).json()
    row = db_session.get(ClaimCheck, saved["id"])
    results = {**row.results, "versions": {k: v for k, v in row.results["versions"].items()
                                           if k not in ("search", "cleanup", "number_check")}}
    for claim in results["claims"]:
        for evidence in claim["evidence"]:
            evidence.pop("number_check")
    row.results = results
    db_session.commit()

    detail = client.get(f"/claim-checks/{saved['id']}").json()
    assert {k: detail["versions"][k] for k in ("search", "cleanup", "number_check")} == {
        "search": "terms", "cleanup": False, "number_check": "off"}
    assert detail["claims"][0]["evidence"][0]["number_check"] is None
