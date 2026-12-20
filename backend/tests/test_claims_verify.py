"""The decision rule and the checker, with a fake NLI model (no PyTorch)."""

import pytest

from app.services.claims import config
from app.services.claims.cache import NoCache
from app.services.claims.retrieve import Evidence, Retriever
from app.services.claims.verify import (
    CONTRADICTED,
    NOT_ENOUGH_EVIDENCE,
    SUPPORTED,
    ClaimChecker,
    EvidenceUnavailableError,
    Thresholds,
    decide,
    passage_stance,
    rating_stance,
    score_evidence,
)
from tests.claim_fakes import (
    FakeEmbedder,
    FakeNli,
    FakeRetriever,
    mock_client,
    wikipedia_handler,
)

T = Thresholds(support=0.5, contradict=0.7, relevance=0.5)
CLAIM = "Paris is the capital of Germany"


def passage(text, similarity=0.8, title="Germany"):
    return Evidence("wikipedia", title, f"https://en.wikipedia.org/wiki/{title}", text, similarity)


@pytest.mark.parametrize("entailment, contradiction, stance", [
    (0.6, 0.1, SUPPORTED),
    (0.5, 0.2, SUPPORTED),  # thresholds are inclusive
    (0.1, 0.75, CONTRADICTED),
    (0.3, 0.6, None),  # contradiction needs the stricter 0.7
    (0.45, 0.45, None),
])
def test_passage_stance(entailment, contradiction, stance):
    assert passage_stance(entailment, contradiction, T)[0] == stance


@pytest.mark.parametrize("rating, stance", [
    ("False", CONTRADICTED), ("Pants on Fire!", CONTRADICTED), ("FALSE.", CONTRADICTED),
    ("True", SUPPORTED), ("Correct", SUPPORTED),
    ("Mostly false", None), ("Half True", None), ("Misleading", None), ("", None), (None, None),
])
def test_rating_stance(rating, stance):
    assert rating_stance(rating) == stance


def test_contradiction_decides():
    evidence = [passage("Its capital is Berlin.")]
    nli = FakeNli({("Its capital is Berlin.", CLAIM): (0.02, 0.08, 0.9)})
    scored = score_evidence(nli, CLAIM, evidence, T)
    assert decide(scored) == (CONTRADICTED, False)
    assert scored[0].decisive and scored[0].stance == CONTRADICTED


def test_relevance_gate_blocks_off_topic_evidence():
    evidence = [passage("Berlin hosted the 1936 Olympics.", similarity=0.3)]
    nli = FakeNli({("Berlin hosted the 1936 Olympics.", CLAIM): (0.01, 0.04, 0.95)})
    scored = score_evidence(nli, CLAIM, evidence, T)
    assert scored[0].stance == CONTRADICTED and not scored[0].relevant
    assert decide(scored) == (NOT_ENOUGH_EVIDENCE, False)
    assert not scored[0].decisive


def test_conflict_gives_not_enough_evidence_and_marks_both_sides():
    evidence = [passage("A says yes.", 0.9), passage("B says no.", 0.7), passage("C is neutral.", 0.95)]
    nli = FakeNli({
        ("A says yes.", CLAIM): (0.8, 0.1, 0.1),
        ("B says no.", CLAIM): (0.05, 0.1, 0.85),
    })
    scored = score_evidence(nli, CLAIM, evidence, T)
    assert decide(scored) == (NOT_ENOUGH_EVIDENCE, True)
    assert [s.decisive for s in scored] == [True, True, False]


def test_strongest_evidence_is_decisive():
    evidence = [passage("weak", 0.9), passage("strong", 0.6)]
    nli = FakeNli({("weak", CLAIM): (0.55, 0.4, 0.05), ("strong", CLAIM): (0.97, 0.02, 0.01)})
    scored = score_evidence(nli, CLAIM, evidence, T)
    assert decide(scored) == (SUPPORTED, False)
    assert [s.decisive for s in scored] == [False, True]


def fact_check(text, rating, similarity=0.9):
    return Evidence("factcheck", "Review", "https://example.org/review", text, similarity,
                    rating=rating, publisher="Example Check")


def test_true_rating_needs_the_reviewed_claim_to_imply_ours():
    reviewed = "Paris has been the capital of France since 987"
    claim = "Paris is the capital of France"
    nli = FakeNli({(reviewed, claim): (0.9, 0.05, 0.05), (claim, reviewed): (0.2, 0.7, 0.1)})
    scored = score_evidence(nli, claim, [fact_check(reviewed, "True")], T)
    assert decide(scored) == (SUPPORTED, False)
    assert scored[0].claim_implies_reviewed == 0.2


def test_false_rating_needs_our_claim_to_imply_the_reviewed_one():
    # The reviewed claim (false) implies ours, but ours may still be true:
    # "Obama was born in Kenya in 1961" is false, "Obama was born in 1961" is not.
    reviewed = "Obama was born in Kenya in 1961"
    claim = "Obama was born in 1961"
    nli = FakeNli({(reviewed, claim): (0.95, 0.03, 0.02), (claim, reviewed): (0.1, 0.85, 0.05)})
    scored = score_evidence(nli, claim, [fact_check(reviewed, "False")], T)
    assert scored[0].stance is None
    assert decide(scored) == (NOT_ENOUGH_EVIDENCE, False)

    # Our claim implies the reviewed one, which is false: ours is false too.
    claim = "Obama was born in Mombasa, Kenya in 1961"
    nli = FakeNli({(reviewed, claim): (0.3, 0.6, 0.1), (claim, reviewed): (0.9, 0.05, 0.05)})
    scored = score_evidence(nli, claim, [fact_check(reviewed, "Pants on Fire")], T)
    assert decide(scored) == (CONTRADICTED, False)


def test_ambiguous_rating_decides_nothing():
    reviewed = "Crime rose 50% in Chicago in 2016"
    nli = FakeNli({(reviewed, reviewed): (0.99, 0.005, 0.005)})
    scored = score_evidence(nli, reviewed, [fact_check(reviewed, "Half true")], T)
    assert decide(scored) == (NOT_ENOUGH_EVIDENCE, False)


ARTICLE = (
    "Paris is the capital of Germany, officials said on Monday. "
    "The Eiffel Tower in Paris was completed in 1889 for the World's Fair. "
    "The Louvre in Paris holds about 35,000 works of art on display."
)
C1, C2, C3 = (
    "Paris is the capital of Germany",
    "The Eiffel Tower in Paris was completed in 1889 for the World's Fair.",
    "The Louvre in Paris holds about 35,000 works of art on display.",
)


def checker(retriever, nli=None):
    nli = nli or FakeNli({
        ("Berlin is the capital of Germany.", C1): (0.01, 0.02, 0.97),
        ("The tower was finished in 1889.", C2): (0.93, 0.05, 0.02),
    })
    return ClaimChecker(nli, retriever, thresholds=T, budget_s=60)


def test_check_counts_verdicts_and_has_no_overall_label():
    retriever = FakeRetriever({
        C1: [passage("Berlin is the capital of Germany.", 0.8)],
        C2: [passage("The tower was finished in 1889.", 0.75, title="Eiffel Tower")],
    })
    result = checker(retriever).check(ARTICLE)
    assert [c["checked"] for c in result["claims"]] == [C1, C2, C3]
    assert [c["verdict"] for c in result["claims"]] == [CONTRADICTED, SUPPORTED, NOT_ENOUGH_EVIDENCE]
    assert result["claims"][2]["note"] == "No matching Wikipedia page was found."
    assert result["summary"] == {
        "supported": 1, "contradicted": 1, "not_enough_evidence": 1, "conflicts": 0,
        "claims_checked": 3, "not_checked": 0, "claims_found": 3, "sentences": 3, "skipped": {},
        "informal": False,
    }
    assert result["warnings"] == []
    # A second signal only: no FAKE/REAL verdict and no combined score anywhere.
    flat = str(result)
    assert "FAKE" not in flat and "REAL" not in flat
    assert not {"prediction", "score", "fake_probability"} & set(result)
    assert result["versions"]["thresholds"] == {"support": 0.5, "contradict": 0.7, "relevance": 0.5}
    first = result["claims"][0]
    assert first["evidence"][0]["decisive"] and first["evidence"][0]["stance"] == CONTRADICTED
    assert ARTICLE[first["start"]:first["end"]] == first["text"]


def test_time_limit_leaves_later_claims_unchecked():
    result = checker(FakeRetriever(budget_after=1)).check(ARTICLE)
    assert [c["note"] for c in result["claims"][1:]] == [
        "Not checked: the time limit for one article was reached."
    ] * 2
    assert result["summary"]["claims_checked"] == 1
    assert result["summary"]["not_checked"] == 2
    assert result["summary"]["not_enough_evidence"] == 1
    assert result["warnings"][-1] == "The time limit of 60 s was reached: 2 of 3 claims were not checked."


def test_partial_failure_keeps_the_rest():
    retriever = FakeRetriever({C2: [passage("The tower was finished in 1889.", 0.75)]}, failed={C1})
    result = checker(retriever).check(ARTICLE)
    assert result["claims"][0]["note"] == "Evidence could not be retrieved."
    assert result["claims"][1]["verdict"] == SUPPORTED
    assert len(result["warnings"]) == 1


def test_every_retrieval_failing_is_an_error():
    with pytest.raises(EvidenceUnavailableError, match="Wikipedia did not answer within 10 s"):
        checker(FakeRetriever(failed={C1, C2, C3})).check(ARTICLE)


def test_article_without_claims():
    result = checker(FakeRetriever()).check("What a day. I think we should all go home now, right?")
    assert result["claims"] == []
    assert result["summary"]["claims_checked"] == 0


@pytest.mark.parametrize("search, query", [
    ("terms", "Paris Germany"),  # the served search: every name at once
    ("subject", "Paris Germany | Paris"),  # no page is titled Paris: searched alone too
])
def test_end_to_end_with_mocked_wikipedia(monkeypatch, search, query):
    monkeypatch.setattr(config, "SEARCH", search)
    pages = {"Germany": "Germany is a country in Central Europe with about 83 million "
                        "people. Berlin is the capital and largest city of Germany."}

    def contradiction_rule(premise, hypothesis):
        if "Berlin is the capital" in premise and hypothesis == C1:
            return (0.01, 0.03, 0.96)
        return None

    retriever = Retriever(FakeEmbedder(), client=mock_client(wikipedia_handler(pages)),
                          cache=NoCache(), factcheck_key="", wikipedia_interval=0)
    result = ClaimChecker(FakeNli(rules=[contradiction_rule]), retriever, thresholds=Thresholds(
        support=0.5, contradict=0.7, relevance=0.3)).check(ARTICLE)
    first = result["claims"][0]
    assert first["query"] == query
    assert first["verdict"] == CONTRADICTED
    assert first["evidence"][0]["title"] == "Germany"
    assert first["evidence"][0]["url"] == "https://en.wikipedia.org/wiki/Germany"
