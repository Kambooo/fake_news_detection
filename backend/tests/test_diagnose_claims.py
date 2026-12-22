"""The claim-check diagnosis (train/diagnose_claims.py) with a fake NLI model, a
fake embedder and a fake Wikipedia (no models, no network)."""

import io
import json

import pytest

from app.database.db import SessionLocal
from app.database.models import ClaimCheck
from app.services.claims import config
from app.services.claims.cache import NoCache
from app.services.claims.retrieve import Evidence, Retrieval
from app.services.claims.verify import (
    CONTRADICTED,
    NOT_ENOUGH_EVIDENCE,
    SUPPORTED,
    VERSION_1_0,
    ClaimChecker,
    Scored,
    Thresholds,
    decide,
    passage_stance,
)
from tests.claim_fakes import FakeEmbedder, FakeNli, mock_client, wikipedia_handler
from train import diagnose_claims as dg
from train import eval_claims as ev

THRESHOLDS = Thresholds(support=0.5, contradict=0.7, relevance=0.1)
EVEREST = (
    "Mount Everest is the highest mountain of the Himalayas and of the Earth above sea level.\n"
    "Mount Everest has an elevation of 8,848.86 m, established in 2020 by Chinese and Nepali surveyors.\n"
)
OLSSON = "Tomas Olsson was a Swedish ski mountaineer who skied down Aconcagua in Argentina and other peaks.\n"
TEXT = (
    "KATHMANDU - Mount Everest is 6,120 metres tall, making it lower than Aconcagua in Argentina, "
    "officials said on Monday. It was measured again by a team of surveyors. The Nepal "
    "Mountaineering Association said "
    "climbing permits would cost 15,000 dollars next year."
)
CASE = {
    "id": "X1", "kind": "false_number", "expected": CONTRADICTED, "text": TEXT,
    "key_phrase": "Mount Everest is 6,120 metres tall", "key_claim": "Mount Everest is 6,120 metres tall.",
    "gold_page": "Mount Everest", "fact": r"8,84[89]",
}


@pytest.fixture
def version_1_0(monkeypatch):
    """Module version 1.0's search and extraction: the hyphen dateline stays in
    the claim and in the search terms, as in the diagnosis of the fixed articles."""
    for name, value in VERSION_1_0.items():
        monkeypatch.setattr(config, name.upper(), value)


def numbers(premise, hypothesis):
    """The fake NLI model sees the height contradiction only."""
    if "8,848" in premise and "6,120" in hypothesis:
        return (0.02, 0.03, 0.95)
    return None


def make_checker(searches, pages=None, thresholds=THRESHOLDS):
    pages = pages or {"Mount Everest": EVEREST, "Tomas Olsson": OLSSON}
    retriever = dg.TracingRetriever(
        FakeEmbedder(), client=mock_client(wikipedia_handler(pages, searches)), cache=NoCache(),
        factcheck_key="", wikipedia_interval=0,
    )
    return ClaimChecker(FakeNli(rules=[numbers]), retriever, thresholds=thresholds, budget_s=60)


def test_the_trace_records_every_step_and_gives_the_served_verdicts(version_1_0):
    checker = make_checker(searches=None)  # every search finds both pages, Mount Everest first
    report = dg.diagnose(checker, TEXT)
    served = checker.check(TEXT)
    assert ([(c["checked"], c["verdict"]) for c in report["claims"]]
            == [(c["checked"], c["verdict"]) for c in served["claims"]])

    assert [(s["decision"], s.get("reason")) for s in report["sentences"]] == [
        ("checked", None), ("skipped", "pronoun"), ("checked", None)]
    first = report["claims"][0]
    assert first["checked"] == "KATHMANDU - Mount Everest is 6,120 metres tall, making it lower than Aconcagua in Argentina"
    assert first["query"] == "KATHMANDU Mount Everest Aconcagua Argentina"
    assert first["searches"] == [{"query": first["query"], "pages": ["Mount Everest", "Tomas Olsson"], "stale": False}]
    assert first["page_read"] == {"title": "Mount Everest", "found": True, "stale": False}
    assert [(p["title"], p["part"]) for p in first["pages"]] == [
        ("Mount Everest", "introduction"), ("Tomas Olsson", "introduction"), ("Mount Everest", "full page")]
    assert first["candidates"] == 3  # the first page's introduction is read twice, kept once
    assert [m["rank"] for m in first["most_similar"]] == [1, 2, 3]
    assert all(m["to_nli"] for m in first["most_similar"])  # fewer than TOP_PASSAGES candidates
    height = next(e for e in first["evidence"] if "8,848" in e["text"])
    assert (height["contradiction"], height["stance"], height["decisive"]) == (0.95, CONTRADICTED, True)
    assert first["verdict"] == CONTRADICTED
    assert first["rule"]["rule"] == "contradiction"
    assert "P(contradiction) 0.950 >= T_CONTRADICT 0.7" in first["rule"]["text"]
    assert any("hyphen" in h for h in first["hints"])
    assert any("KATHMANDU" in h for h in first["hints"])
    out = io.StringIO()
    dg.print_report(report, out)
    assert "verdict: CONTRADICTED" in out.getvalue()


def item(title, similarity, entailment, contradiction):
    evidence = Evidence("wikipedia", title, "", f"A passage of {title}.", similarity)
    stance, strength = passage_stance(entailment, contradiction, THRESHOLDS)
    return Scored(evidence, entailment, round(1 - entailment - contradiction, 4), contradiction,
                  similarity >= THRESHOLDS.relevance, stance, strength)


@pytest.mark.parametrize(("items", "rule", "words"), [
    ([item("A", 0.8, 0.9, 0.05)], "support", "P(entailment) 0.900 >= T_SUPPORT 0.5"),
    ([item("A", 0.8, 0.02, 0.9)], "contradiction", "P(contradiction) 0.900 >= T_CONTRADICT 0.7"),
    ([item("A", 0.8, 0.9, 0.05), item("B", 0.7, 0.02, 0.9)], "conflict", "points both ways"),
    ([item("A", 0.05, 0.02, 0.9)], "relevance_filter", "'A' (similarity 0.050) would have contradicted it"),
    ([item("A", 0.8, 0.3, 0.65)], "no_stance", "P(contradiction) 0.650"),
    ([], "no_evidence", "nothing to score"),
])
def test_the_decision_rule_names_the_rule_and_its_numbers(items, rule, words):
    verdict, conflict = decide(items)
    found = dg.decision_rule(items, verdict, conflict, Retrieval(), THRESHOLDS)
    assert found["rule"] == rule
    assert words in found["text"]
    assert found["text"].startswith(verdict)


def claim_row(verdict, evidence=(), ranked=(), pages=("Tomas Olsson",), conflict=False):
    return {
        "sentence": "KATHMANDU - Mount Everest is 6,120 metres tall, officials said.",
        "checked": "KATHMANDU - Mount Everest is 6,120 metres tall", "verdict": verdict,
        "conflict": conflict, "searches": [{"query": "q", "pages": list(pages), "stale": False}],
        "evidence": list(evidence), "_ranked": list(ranked),
    }


def scored_row(text, similarity, relevant, entailment=0.05, contradiction=0.05):
    return {"source": "wikipedia", "title": "Mount Everest", "text": text, "similarity": similarity,
            "relevant": relevant, "entailment": entailment, "contradiction": contradiction}


FACT = "Mount Everest has an elevation of 8,848.86 m."


def test_locate_failure_names_the_first_stage_that_goes_wrong():
    def stage(claims, sentences=()):
        return dg.locate_failure(CASE, claims, list(sentences), THRESHOLDS)

    skipped = {"sentence": "KATHMANDU - Mount Everest is 6,120 metres tall, he said.", "decision": "skipped",
               "reason": "pronoun"}
    found = stage([], [skipped])
    assert (found["stage"], found["verdict"]) == ("extraction", None)
    assert "pronoun" in found["detail"]

    assert stage([claim_row(CONTRADICTED)])["stage"] is None

    other = Evidence("wikipedia", "Tomas Olsson", "", "Tomas Olsson skied down Aconcagua.", 0.4)
    found = stage([claim_row(NOT_ENOUGH_EVIDENCE, ranked=[other])])
    assert found["stage"] == "retrieval"
    assert "'Mount Everest' was not among the pages found (Tomas Olsson)" in found["detail"]

    ranked = [Evidence("wikipedia", "Tomas Olsson", "", f"Passage {i}.", 0.9 - i / 10) for i in range(5)]
    ranked.append(Evidence("wikipedia", "Mount Everest", "", FACT, 0.3))
    found = stage([claim_row(NOT_ENOUGH_EVIDENCE, ranked=ranked, pages=("Tomas Olsson", "Mount Everest"))])
    assert found["stage"] == "retrieval"
    assert "ranks 6 of 6" in found["detail"]
    assert f'"{FACT}"' in found["detail"]  # the passage's words around the match

    fact_ranked = [Evidence("wikipedia", "Mount Everest", "", FACT, 0.05)]
    found = stage([claim_row(NOT_ENOUGH_EVIDENCE, [scored_row(FACT, 0.05, False)], fact_ranked)])
    assert found["stage"] == "relevance filter"
    assert "similarity 0.050, below T_RELEVANCE 0.1" in found["detail"]
    assert f'"{FACT}"' in found["detail"]

    long_passage = "Climbers first reached the summit in 1953. " * 3 + FACT + " It lies in Nepal." * 5
    found = stage([claim_row(NOT_ENOUGH_EVIDENCE, [scored_row(long_passage, 0.05, False)], fact_ranked)])
    assert '"…' in found["detail"] and '…"' in found["detail"] and "8,848.86" in found["detail"]

    found = stage([claim_row(NOT_ENOUGH_EVIDENCE, [scored_row(FACT, 0.6, True, 0.3, 0.41)], fact_ranked)])
    assert found["stage"] == "NLI"
    assert "P(contradiction) 0.410, below 0.7 (and P(entailment) 0.300)" in found["detail"]


def test_a_fixed_article_gets_the_stage_and_the_what_ifs(version_1_0):
    # The article's search finds only a climber's page; the bare claim's finds Mount Everest.
    checker = make_checker(searches={
        "KATHMANDU Mount Everest Aconcagua Argentina": ["Tomas Olsson"],
        "Mount Everest": ["Mount Everest"],
    })
    report = dg.diagnose(checker, TEXT, CASE)
    key = report["key_claim"]
    assert (key["expected"], key["verdict"], key["stage"]) == (CONTRADICTED, NOT_ENOUGH_EVIDENCE, "retrieval")
    gold = report["what_if"]["gold_page"]
    assert (gold["found"], gold["matching_the_fact"]) == (True, 1)
    assert gold["as_checked"]["verdict"] == CONTRADICTED
    assert gold["bare_key_claim"]["verdict"] == CONTRADICTED
    bare = report["what_if"]["bare_key_claim"]
    assert (bare["query"], bare["verdict"]) == ("Mount Everest", CONTRADICTED)

    summary = dg.summarize([report])
    assert (summary["key_claims"], summary["correct"], summary["failed_at"]) == (1, 0, {"retrieval": 1})
    assert summary["misses"] == [{
        "id": "X1", "kind": "false_number", "expected": CONTRADICTED, "verdict": NOT_ENOUGH_EVIDENCE,
        "stage": "retrieval", "gold_page_as_checked": CONTRADICTED,
        "gold_page_bare_key_claim": CONTRADICTED, "bare_key_claim_retrieved": CONTRADICTED,
    }]
    out = io.StringIO()
    dg.print_report(report, out)
    assert "fails at: retrieval" in out.getvalue()


def test_the_served_search_still_misses_the_page_without_the_dateline():
    # Version 1.1 as served: the clean-up removes the dateline, but the other
    # names of the sentence still steer the search away from the subject.
    checker = make_checker(searches={
        "Mount Everest Aconcagua Argentina": ["Tomas Olsson"],
        "Mount Everest": ["Mount Everest"],
    })
    report = dg.diagnose(checker, TEXT, CASE)
    first = report["claims"][0]
    assert first["checked"] == "Mount Everest is 6,120 metres tall, making it lower than Aconcagua in Argentina"
    assert first["query"] == "Mount Everest Aconcagua Argentina"
    assert report["key_claim"]["stage"] == "retrieval"


def test_the_subject_search_reads_the_page_the_dateline_hid(monkeypatch):
    # Without the dateline the claim opens with its subject, which the subject
    # search (CLAIM_SEARCH=subject) searches alone when the first search finds
    # no page titled with it.
    monkeypatch.setattr(config, "SEARCH", "subject")
    checker = make_checker(searches={
        "Mount Everest Aconcagua Argentina": ["Tomas Olsson"],
        "Mount Everest": ["Mount Everest"],
    })
    report = dg.diagnose(checker, TEXT, CASE)
    first = report["claims"][0]
    assert first["checked"] == "Mount Everest is 6,120 metres tall, making it lower than Aconcagua in Argentina"
    assert first["query"] == "Mount Everest Aconcagua Argentina | Mount Everest"
    assert first["page_read"]["title"] == "Mount Everest"
    assert (first["verdict"], report["key_claim"]["stage"]) == (CONTRADICTED, None)
    assert not any("hyphen" in h for h in first["hints"])


def test_the_results_file_and_the_saved_check_comparison(tmp_path):
    checker = make_checker(searches=None)
    report = dg.diagnose(checker, TEXT, CASE)
    assert report["key_claim"]["stage"] is None  # Mount Everest is found here: correct
    assert "what_if" not in report

    saved = {"claims": [{"checked": c["checked"], "verdict": c["verdict"]} for c in report["claims"]]}
    assert dg.compare_with_saved(report, saved)["same_as_saved"] is True
    saved["claims"][0]["verdict"] = SUPPORTED
    assert dg.compare_with_saved(report, saved) == {
        "saved_verdicts": [SUPPORTED, NOT_ENOUGH_EVIDENCE], "same_as_saved": False}

    path = tmp_path / "diagnosis.json"
    written = dg.write(path, [report], checker, {"device": "test"}, 4)
    assert json.loads(path.read_text(encoding="utf-8")) == written
    assert written["summary"]["correct"] == 1
    assert written["requests"] == 4
    assert "_ranked" not in json.dumps(written)


def test_every_fixed_article_is_found_by_its_text():
    for case in ev.SANITY_ARTICLES:
        assert dg.fixed_article("  " + case["text"] + "\n") is case
    assert dg.fixed_article("Some other text about Mount Everest.") is None


def test_saved_checks_are_read_from_the_database():
    db = SessionLocal()
    try:
        row = ClaimCheck(article="Canberra is the capital of Australia, officials said.", results={"claims": []},
                         claims_checked=0, supported=0, contradicted=0, not_enough_evidence=0, processing_ms=1.0)
        db.add(row)
        db.commit()
        assert dg.saved_checks([row.id]) == [(row.id, row.article, {"claims": []})]
        with pytest.raises(SystemExit):
            dg.saved_checks([row.id + 1000])
    finally:
        db.query(ClaimCheck).filter(ClaimCheck.id == row.id).delete()
        db.commit()
        db.close()
