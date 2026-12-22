"""The claim-check evaluation's helpers (train/eval_claims.py): its synthetic
sets, summaries, review sample and CSV, without models or network."""

import csv
import json
import math
import re

import pandas as pd
import pytest

from app.services.claims.extract import extract_claims
from train import eval_claims as ev

S, C, N = ev.SUPPORTED, ev.CONTRADICTED, ev.NOT_ENOUGH_EVIDENCE


def test_sanity_set_has_20_pairs_of_a_true_and_a_false_claim():
    claims = ev.SANITY_CLAIMS
    assert len(claims) == 40
    assert len({c["id"] for c in claims}) == 40
    pairs = {}
    for c in claims:
        pairs.setdefault(c["pair"], []).append(c)
    assert len(pairs) == 20
    for members in pairs.values():
        assert sorted(m["expected"] for m in members) == [C, S]
        assert len({m["kind"] for m in members}) == 1
    kinds = [members[0]["kind"] for members in pairs.values()]
    assert kinds.count("true_false") == 14
    assert kinds.count("negation") == 6


def test_real_fact_articles_differ_only_in_the_key_claim_which_is_extracted():
    by_pair = {}
    for case in ev.REAL_FACT_CASES:
        by_pair.setdefault(case["pair"], {})[case["version"]] = case
    assert len(by_pair) == 3
    for pair in by_pair.values():
        true, false = pair["true"], pair["false"]
        assert (true["expected"], false["expected"]) == (S, C)
        assert true["text"].replace(true["key_claim"], "KEY") == false["text"].replace(false["key_claim"], "KEY")
        for case in (true, false):
            claims = extract_claims(case["text"]).claims
            result = {"claims": [{"checked": c.checked, "verdict": S} for c in claims]}
            assert ev.key_claim_verdict(case, result) == S


def test_fixed_test_articles_have_an_extracted_key_claim_and_an_expected_verdict():
    cases = ev.SANITY_ARTICLES
    assert [c["id"] for c in cases] == [f"T{i}" for i in range(1, 10)]
    assert sorted(c["expected"] for c in cases).count(S) == 3  # T6, T7, T8; six false or negated
    for case in cases:
        assert case["expected"] in (S, C)
        assert 20 <= len(case["text"]) <= 50_000 and case["text"] == case["text"].strip()
        assert case["text"].count(case["key_phrase"]) == 1
        assert case["gold_page"] and re.compile(case["fact"])
        claims = extract_claims(case["text"]).claims  # the key sentence is checked
        result = {"claims": [{"text": c.text, "verdict": S} for c in claims]}
        assert ev.key_sentence_verdict(case, result) == S, case["id"]
    assert ev.key_sentence_verdict(cases[0], {"claims": [{"text": "Another sentence.", "verdict": S}]}) is None


def test_fixed_article_summary_counts_correct_wrong_and_missed():
    rows = [
        {"kind": "true", "expected": S, "key_verdict": S},
        {"kind": "true", "expected": S, "key_verdict": N},
        {"kind": "false_number", "expected": C, "key_verdict": S},  # wrong
        {"kind": "false_number", "expected": C, "key_verdict": None},  # key sentence not checked
    ]
    summary = ev.summarize_articles(rows)
    assert {k: summary[k] for k in ("n", "correct", "wrong", "missed")} == {
        "n": 4, "correct": 1, "wrong": 1, "missed": 2}
    assert summary["key_sentence_not_checked"] == 1
    assert summary["by_expected"][S] == {"n": 2, "correct": 1, "wrong": 0, "missed": 1}
    assert summary["by_kind"]["false_number"] == {"n": 2, "correct": 0, "wrong": 1, "missed": 1}


def row(pair, expected, verdict, kind="true_false", topic="capital", conflict=False):
    return {"pair": pair, "expected": expected, "verdict": verdict, "kind": kind,
            "topic": topic, "conflict": conflict}


def test_sanity_summary_counts_misses_and_wrong_verdicts_apart():
    rows = [
        row("P1", S, S), row("P1", C, C),  # both right, opposite verdicts
        row("P2", S, N), row("P2", C, C),  # a miss
        row("P3", S, C, kind="negation", topic="science"), row("P3", C, C, kind="negation", topic="science"),
    ]
    summary = ev.summarize_sanity(rows)
    assert summary["n"] == 6
    assert summary["correct"] == 4
    assert summary["accuracy"] == round(4 / 6, 4)
    assert summary["decided"] == 5
    assert summary["wrong"] == 1
    assert summary["accuracy_when_decided"] == 0.8
    assert summary["confusion"][S] == {S: 1, C: 1, N: 1}
    assert summary["pairs"] == {"n": 3, "both_correct": 1, "opposite_verdicts": 1}
    assert summary["by_kind"]["negation"] == {"n": 2, "correct": 1, "wrong": 1}


def claim(verdict, conflict=False):
    return {"verdict": verdict, "conflict": conflict}


def test_news_summary_shares_and_time_limit():
    articles = [
        {"dataset": "ISOT", "label": "FAKE", "claims": [claim(S), claim(N), claim(N, conflict=True)],
         "claims_checked": 3, "claims_found": 5, "sentences": 9, "requests": 6, "ms_first": 120_000,
         "ms_cached": 1500, "cached_verdicts_differ": False, "warnings": ["w"]},
        {"dataset": "WELFake", "label": "REAL", "claims": [], "claims_checked": 0, "claims_found": 0,
         "sentences": 2, "requests": 0, "ms_first": 30, "ms_cached": 20,
         "cached_verdicts_differ": False, "warnings": []},
    ]
    summary = ev.summarize_news(articles, served_budget_s=90)
    overall = summary["overall"]
    assert (overall["claims"], overall["supported"], overall["not_enough_evidence"]) == (3, 1, 2)
    assert overall["conflicts"] == 1
    assert overall["share_supported"] == round(1 / 3, 4)
    assert overall["articles_with_a_decided_claim"] == 1
    assert summary["by_label"]["REAL"]["claims"] == 0
    assert summary["by_label"]["REAL"]["share_supported"] is None
    assert set(summary["by_dataset_and_label"]) == {"ISOT FAKE", "WELFake REAL"}
    assert summary["articles_without_claims"] == 1
    assert summary["articles_with_more_check_worthy_than_checked"] == 1
    assert summary["articles_over_served_budget"] == 1
    assert summary["seconds_first_pass"]["max"] == 120.0
    assert summary["articles_with_warnings"] == 1


def decided(verdict, i):
    return {"verdict": verdict, "claim": f"{verdict} {i}"}


def test_review_sample_is_balanced_deterministic_and_fills_from_the_larger_side():
    pool = [decided(S, i) for i in range(40)] + [decided(C, i) for i in range(10)]
    picked = ev.pick_review(pool, size=50)
    assert len(picked) == 50
    assert sum(p["verdict"] == C for p in picked) == 10
    assert picked == ev.pick_review(pool, size=50)
    even = [decided(S, i) for i in range(30)] + [decided(C, i) for i in range(30)]
    assert sum(p["verdict"] == S for p in ev.pick_review(even, size=50)) == 25
    assert len(ev.pick_review(pool[:3], size=50)) == 3


def test_review_csv_round_trip_and_summary(tmp_path):
    rows = [
        {"verdict": S, "claim": "Ottawa is the capital of Canada; really", "evidence_text": "line one\nline two"},
        {"verdict": C, "claim": "Claim two"},
        {"verdict": C, "claim": "Claim three"},
        {"verdict": C, "claim": "Claim four"},
    ]
    path = tmp_path / "review.csv"
    ev.write_review_csv(rows, path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM for Excel
    read = ev.read_review_csv(path)
    assert [r["review_id"] for r in read] == ["R01", "R02", "R03", "R04"]
    assert read[0]["claim"] == rows[0]["claim"]
    assert read[0]["evidence_text"] == "line one\nline two"

    marks = [("correct", ""), ("Wrong", "yes"), ("wrong", "no"), ("", "")]
    for r, (mark, mismatch) in zip(read, marks):
        r["mark"], r["time_mismatch"] = mark, mismatch
    # as if saved again by a spreadsheet that uses commas
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=ev.REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(read)
    summary = ev.summarize_review(ev.read_review_csv(path))
    assert (summary["rows"], summary["marked"]) == (4, 3)
    assert summary["overall"] == {"marked": 3, "correct": 1, "wrong": 2, "irrelevant": 0,
                                  "share_correct": round(1 / 3, 4),
                                  "share_correct_interval": {"low": 0.0615, "high": 0.7923}}
    assert summary["by_verdict"][S]["share_correct"] == 1.0
    assert summary["wrong_contradicted"] == 2
    assert summary["wrong_contradicted_from_time_mismatch"] == 1

    read[3]["mark"] = "maybe"
    with pytest.raises(ValueError, match="R04"):
        ev.summarize_review(read)


def test_wilson_interval_matches_published_values():
    # Newcombe (1998), Table I: 0/10 -> 0-0.2775; 1/29 -> 0.0061-0.1718
    assert ev.wilson_interval(0, 10) == {"low": 0.0, "high": 0.2775}
    assert ev.wilson_interval(1, 29) == {"low": 0.0061, "high": 0.1718}
    assert ev.wilson_interval(5, 5)["high"] == 1.0
    assert ev.wilson_interval(0, 0) is None


def test_review_records_who_marked_the_sheet(tmp_path, monkeypatch):
    path = tmp_path / "review.csv"
    ev.write_review_csv([{"verdict": S, "mark": "correct"}], path)
    saved = {}
    monkeypatch.setattr(ev, "update_section", lambda name, data: saved.update({name: data}))

    ev.run_review(path, marked_by="Reviewer A")
    assert saved["review"]["marked_by"] == "Reviewer A"
    assert saved["review"]["rules"] == ev.REVIEW_RULES
    assert saved["review"]["summary"]["overall"]["correct"] == 1
    ev.run_review(path)
    assert saved["review"]["marked_by"] == "by hand"


def test_update_section_keeps_the_other_sections(tmp_path):
    path = tmp_path / "eval.json"
    ev.update_section("sanity", {"n": 40}, path=path)
    ev.update_section("news", {"n": 100}, path=path)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["sanity"] == {"n": 40}
    assert report["news"] == {"n": 100}
    assert report["fever"] is None
    assert report["liar"] is None
    assert "note" in report
    with pytest.raises(ValueError):
        ev.update_section("other", {}, path=path)


def test_find_raw_text_matches_title_and_cleaned_text():
    raw = pd.DataFrame({
        "title": ["Same title", "Same title", math.nan],
        "text": ["First VERSION", "Second Version", "No Title Here"],
    })
    clean = str.lower
    assert ev.find_raw_text(raw, "Same title", "second version", clean) == "Second Version"
    assert ev.find_raw_text(raw, math.nan, "no title here", clean) == "No Title Here"
    with pytest.raises(LookupError):
        ev.find_raw_text(raw, "Same title", "third version", clean)


def test_counting_cache_counts_stored_answers(tmp_path):
    cache = ev.CountingCache(tmp_path, max_age_days=1)
    cache.set("a", {"x": 1})
    cache.set("b", {"x": 2})
    assert cache.stored == 2
    assert cache.get("a") == {"x": 1}


def evidence(similarity, decisive=False):
    return {"source": "wikipedia", "title": f"T{similarity}", "url": "u", "text": "x" * 500,
            "similarity": similarity, "entailment": 0.1, "contradiction": 0.2, "relevant": True,
            "decisive": decisive, "rating": None}


def test_evidence_summary_prefers_decisive_items_and_truncates():
    items = [evidence(0.9), evidence(0.6, decisive=True), evidence(0.5)]
    assert [e["title"] for e in ev.evidence_summary(items)] == ["T0.6"]
    assert [e["title"] for e in ev.evidence_summary(items[::2])] == ["T0.9"]
    assert len(ev.evidence_summary(items, text_chars=100)[0]["text"]) == 100


def test_liar_sample_is_balanced_deterministic_and_skips_half_true():
    liar = pd.DataFrame({
        "id": [f"{i}.json" for i in range(30)],
        "rating": ["false", "true", "half-true"] * 10,
        "statement": [f"Statement {i}" for i in range(30)],
        "split": ["train"] * 30,
    })
    sample = ev.liar_sample(liar, per_side=4)
    assert sample["id"].tolist() == ev.liar_sample(liar, per_side=4)["id"].tolist()
    assert sample["side"].value_counts().to_dict() == {"FAKE": 4, "REAL": 4}
    assert set(sample.loc[sample["side"] == "FAKE", "rating"]) == {"false"}
    assert set(sample.loc[sample["side"] == "REAL", "rating"]) == {"true"}
    assert len(ev.liar_sample(liar, per_side=50)) == 20  # only 10 per side exist


def liar_result(verdicts, relevant):
    """A check() result with one claim per verdict; relevant None = no evidence."""
    claims = [
        {"verdict": v, "conflict": False,
         "note": "No passage was close enough to the claim to decide." if v == N else None,
         "evidence": [] if r is None else [evidence(0.7) | {"relevant": r}]}
        for v, r in zip(verdicts, relevant)
    ]
    n = len(claims)
    return {"claims": claims, "warnings": [],
            "summary": {"sentences": max(n, 1), "claims_found": n, "claims_checked": n}}


def test_liar_rows_and_summary_count_statements_not_claims():
    item = {"id": "1.json", "rating": "false", "side": "FAKE", "split": "test",
            "statement": "Says the tax rose."}
    rows = [
        ev.liar_row(item, liar_result([S, C], [True, True])) | {"requests": 4, "seconds": 13.0},
        ev.liar_row(item, liar_result([N], [False])) | {"requests": 2, "seconds": 6.5},
        ev.liar_row(item | {"side": "REAL", "rating": "true"}, liar_result([], []))
        | {"requests": 0, "seconds": 0.1},
    ]
    assert "statement" not in rows[0]  # LIAR texts stay out of the results file
    assert rows[0]["claims"][0]["top_title"] == "T0.7"
    assert rows[1]["evidence_found"] and not rows[1]["relevant_evidence"]

    summary = ev.summarize_liar(rows)
    fake, real = summary["by_side"]["FAKE"], summary["by_side"]["REAL"]
    assert fake["statements"] == 2
    assert fake["with_a_checked_claim"] == 2
    assert fake["with_relevant_evidence"] == 1
    assert fake["with_a_decided_claim"] == 1
    assert fake["with_a_supported_claim"] == fake["with_a_contradicted_claim"] == 1
    assert fake["share_with_evidence"] == 1.0
    assert real["with_a_checked_claim"] == 0
    assert summary["overall"]["statements"] == 3
    assert summary["notes"] == {"No passage was close enough to the claim to decide.": 1}
    assert summary["requests_per_statement"]["max"] == 4


def test_style_refresh_rewrites_only_the_style_scores(tmp_path):
    from train import robustness

    texts = {c["id"]: c["text"] for c in [*robustness.CASES, *ev.REAL_FACT_CASES]}
    pair = ev.REAL_FACT_CASES[0]["pair"]
    true_id, false_id = f"{pair}T", f"{pair}F"
    claim_check = {"claims": [{"verdict": "SUPPORTED"}]}
    section = {
        "created": "2026-12-16T00:00:00+00:00",
        "note": "old note",
        "requests": 7,
        "models": ["logistic"],
        "style_scores_match_robustness_json": True,
        "style_score_mismatches": [],
        "summary": {"b1_supported": False, "real_fact_pairs": [{
            "pair": pair, "as_expected": True,
            "style_real_for_both": {"logistic": True}, "style_change": {"logistic": 0.01}}]},
        "cases": [
            {"id": "A1", "group": "style", "fake_probability": {"logistic": 0.1}, "claim_check": claim_check},
            {"id": true_id, "group": "real_fact", "fake_probability": {"logistic": 0.1},
             "claim_check": claim_check},
            {"id": false_id, "group": "real_fact", "fake_probability": {"logistic": 0.1},
             "claim_check": claim_check},
        ],
    }
    path = tmp_path / "eval.json"
    ev.update_section("sanity", {"kept": True}, path)
    ev.update_section("robustness", section, path)
    robustness_path = tmp_path / "robustness.json"
    robustness_path.write_text(json.dumps({"cases": [
        {"id": "A1", "fake_probability": {"logistic": 0.6, "svm": 0.4}}]}), encoding="utf-8")
    # Scored by text (another robustness case repeats A1's text: it gets 0.6 too).
    new = {texts["A1"]: 0.6, texts[true_id]: 0.7, texts[false_id]: 0.2}

    ev.refresh_style_scores(path, robustness_path, models=["logistic", "svm"],
                            score=lambda text, models: {m: new[text] for m in models})

    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["sanity"] == {"kept": True}
    saved = report["robustness"]
    assert list(saved)[:3] == ["created", "style_scores_updated", "note"]
    assert saved["created"] == "2026-12-16T00:00:00+00:00" and saved["requests"] == 7
    assert saved["note"] == ev.ROBUSTNESS_NOTE
    assert [c["fake_probability"] for c in saved["cases"]] == [
        {"logistic": 0.6, "svm": 0.6}, {"logistic": 0.7, "svm": 0.7}, {"logistic": 0.2, "svm": 0.2}]
    assert all(c["claim_check"] == claim_check for c in saved["cases"])
    assert saved["models"] == ["logistic", "svm"]
    assert saved["style_score_mismatches"] == ["A1"]  # svm: 0.6 now, 0.4 in robustness.json
    assert saved["style_scores_match_robustness_json"] is False
    pair_row = saved["summary"]["real_fact_pairs"][0]
    assert pair_row["as_expected"] is True
    assert pair_row["style_real_for_both"] == {"logistic": False, "svm": False}
    assert pair_row["style_change"] == {"logistic": -0.5, "svm": -0.5}
