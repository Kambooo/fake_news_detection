"""The FEVER evaluation (train/eval_fever.py) on tiny made-up files and fakes:
no download, no models, no network."""

import json

import pytest

from app.services.claims import config
from app.services.claims.cache import NoCache
from app.services.claims.verify import (
    CONTRADICTED,
    NOT_ENOUGH_EVIDENCE,
    SUPPORTED,
    VERSION_1_0,
    ClaimChecker,
    Thresholds,
)
from tests.claim_fakes import FakeEmbedder, FakeNli, mock_client, wikipedia_handler
from train import eval_fever as ef
from train.diagnose_claims import TracingRetriever


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_fever_titles_and_sentences():
    assert ef.fever_title("Soul_Food_-LRB-film-RRB-") == "Soul Food (film)"
    assert ef.detokenize("He was born in 1965 -LRB- age 52 -RRB- , and is `` famous '' .") == (
        'He was born in 1965 (age 52), and is "famous".')
    row = {"evidence": [[[1, 2, "Soul_Food_-LRB-film-RRB-", 0], [1, 3, "Vanessa_Williams", 4]],
                        [[1, 4, "Soul_Food_-LRB-film-RRB-", 1]]]}
    assert ef.gold_pages(row) == ["Soul Food (film)", "Vanessa Williams"]
    assert ef.gold_pages({"evidence": [[[1, 2, None, None]]]}) == []  # NOT ENOUGH INFO
    assert ef.same_page("Soul food (film)", "Soul Food (film)")


def test_gold_evidence_is_read_for_supports_and_refutes_only(tmp_path):
    write_jsonl(tmp_path / "gold_valid.jsonl", [
        {"original_id": 7, "label": "SUPPORTS", "evidence": [["Paris", 0, "Paris is in France ."]]},
        {"original_id": 7, "label": "SUPPORTS", "evidence": [["France", 2, "Its capital is Paris ."]]},
        {"original_id": 8, "label": "NOT ENOUGH INFO", "evidence": [["Mars", 0, "Mars is red ."]]},
    ])
    gold = ef.load_gold("dev", tmp_path)
    assert gold == {7: [[("Paris", "Paris is in France .")], [("France", "Its capital is Paris .")]]}
    premises = ef.oracle_premises([{"id": 7, "claim": "Paris is in France."}], gold)
    assert premises[0][1] == ["Paris: Paris is in France.", "France: Its capital is Paris."]


def test_stratified_sample_is_balanced_and_fixed():
    rows = [{"id": i, "label": ef.LABELS[i % 3]} for i in range(60)]
    first = ef.stratified_sample(rows, 5)
    assert first == ef.stratified_sample(list(reversed(rows)), 5)  # order of the file does not matter
    assert [r["id"] for r in first] == sorted(r["id"] for r in first)
    assert {label: sum(r["label"] == label for r in first) for label in ef.LABELS} == dict.fromkeys(ef.LABELS, 5)


def test_classification_scores():
    expected = [SUPPORTED, SUPPORTED, CONTRADICTED, NOT_ENOUGH_EVIDENCE]
    predicted = [SUPPORTED, NOT_ENOUGH_EVIDENCE, CONTRADICTED, NOT_ENOUGH_EVIDENCE]
    result = ef.classification(expected, predicted)
    assert result["accuracy"] == 0.75
    assert result["per_class"][SUPPORTED] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "n": 2}
    assert result["macro_f1"] == round((2 / 3 + 1 + 2 / 3) / 3, 4)
    assert result["confusion"][SUPPORTED][NOT_ENOUGH_EVIDENCE] == 1
    low, high = ef.bootstrap(expected, predicted, ef.accuracy, n=200)
    assert 0 <= low <= 0.75 <= high <= 1


EVEREST = "Its elevation of 8,848.86 m was established in 2020 by Chinese and Nepali authorities."


def row(text, similarity, entailment, contradiction, title="Mount Everest"):
    return {"title": title, "text": text, "similarity": similarity, "entailment": entailment,
            "neutral": round(1 - entailment - contradiction, 4), "contradiction": contradiction}


RECORDS = [
    {"id": 1, "label": "SUPPORTS", "claim": "Paris is the capital of France.", "verdict": SUPPORTED,
     "evidence": [row("Paris is the capital of France.", 0.8, 0.9, 0.05, "Paris")]},
    {"id": 2, "label": "REFUTES", "claim": "Mount Everest is 6,120 metres tall.",
     "verdict": NOT_ENOUGH_EVIDENCE, "evidence": [row(EVEREST, 0.7, 0.3, 0.2)]},
    {"id": 3, "label": "NOT ENOUGH INFO", "claim": "Paris has 9 bridges.", "verdict": NOT_ENOUGH_EVIDENCE,
     "evidence": [row("Paris has many bridges over the Seine.", 0.45, 0.55, 0.1, "Paris")]},
]


def test_redecide_replays_the_rule_and_the_number_check():
    served = Thresholds(0.5, 0.7, 0.5)
    assert [ef.redecide(r, served) for r in RECORDS] == [r["verdict"] for r in RECORDS]
    # The number check finds 8,848.86 m against 6,120 m on a relevant passage.
    assert ef.redecide(RECORDS[1], served, "decide") == CONTRADICTED
    assert ef.redecide(RECORDS[1], served, "show") == NOT_ENOUGH_EVIDENCE
    # A lower relevance threshold lets the third passage decide.
    assert ef.redecide(RECORDS[2], Thresholds(0.5, 0.7, 0.4)) == SUPPORTED


def run(number_check="off"):
    return {"split": "dev", "per_label": 1, "seed": 42, "records": RECORDS,
            "versions": {"nli_model": "fake-nli", "number_check": number_check,
                         "thresholds": {"support": 0.5, "contradict": 0.7, "relevance": 0.5}}}


def test_analyze_reports_the_number_check_by_label():
    result = ef.analyze(run())
    assert result["replay_mismatches"] == 0
    assert result["number_check_off"]["accuracy"] == round(2 / 3, 4)
    assert result["number_check_decides"]["accuracy"] == 1.0
    check = result["number_check"]
    assert (check["fired"], check["precision"]) == (1, 1.0)
    assert check["by_label"] == {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 0}
    assert check["claims"][0]["check"]["passage"] == ["8,848.86 m"]


def test_an_old_on_off_number_check_is_read_as_a_mode():
    old = run(False)
    assert ef.served_settings(old)[1] == "off"
    assert ef.analyze(old)["replay_mismatches"] == 0  # not decided by the number check
    assert ef.served_settings(run(True))[1] == "decide"


def test_compare_gives_paired_differences():
    base, deciding = run(), run("decide")  # the number check contradicts claim 2
    result = ef.compare(base, deciding)
    assert result["claims"] == 3
    assert result["changed"] == {"better": 1, "worse": 0, "wrong to wrong": 0}
    assert result["accuracy"]["difference"] == round(1 - 2 / 3, 4)
    low, high = result["accuracy"]["ci"]
    assert 0 <= low <= high <= 1
    same = ef.compare(base, deciding, numbers="off")  # both replayed without it
    assert same["changed"] == {"better": 0, "worse": 0, "wrong to wrong": 0}
    assert same["macro_f1"] == {"difference": 0.0, "ci": [0.0, 0.0]}


def test_override_replays_a_run_with_other_thresholds():
    result = ef.override(run(), run(), Thresholds(0.5, 0.7, 0.4))
    # Relevance 0.4 lets the third passage wrongly support claim 3.
    assert result["vs_stored"]["changed"] == {"better": 0, "worse": 1, "wrong to wrong": 0}
    assert result["vs_1.0"] == {**result["vs_stored"], "created": result["vs_1.0"]["created"]}
    assert result["summary"]["accuracy"] == round(1 / 3, 4)


def test_tune_prefers_macro_f1_then_fewer_wrong_contradictions_then_the_defaults():
    grid = {"support": (0.5, 0.6), "contradict": (0.7,), "relevance": (0.4, 0.5)}
    best, rows = ef.tune(RECORDS, grid, Thresholds(0.5, 0.7, 0.5), numbers="decide")
    assert len(rows) == 4
    # relevance 0.4 wrongly supports claim 3; 0.5 is right on all three.
    assert (best["support"], best["relevance"], best["macro_f1"]) == (0.5, 0.5, 1.0)


def test_save_results_keeps_other_entries(tmp_path):
    path = tmp_path / "fever.json"
    ef.save_results({"pipeline": {"dev:1.0": {"a": 1}}}, path)
    ef.save_results({"pipeline": {"dev:1.1": {"b": 2}}, "tuning": {"best": 1}}, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["pipeline"] == {"dev:1.0": {"a": 1}, "dev:1.1": {"b": 2}}
    assert saved["tuning"] == {"best": 1} and saved["note"] == ef.NOTE


def test_run_keys_name_the_settings(monkeypatch):
    assert ef.run_key("test") == "test:1.1+search=terms,number_check=show"  # the served defaults
    for name, value in ef.FIRST_BUILT.items():
        monkeypatch.setattr(config, name.upper(), value)
    assert ef.run_key("dev") == "dev:1.1"
    monkeypatch.setattr(config, "NUMBER_CHECK", "show")
    assert ef.run_key("dev") == "dev:1.1+number_check=show"
    for name, value in VERSION_1_0.items():
        monkeypatch.setattr(config, name.upper(), value)
    assert ef.run_key("dev") == "dev:1.0"


def test_the_served_defaults_follow_the_rules_set_before_the_dev_results():
    """config.py's defaults are the ones the FEVER dev results chose by the
    rules fixed in advance."""
    report = ef.load_results()
    if "tuning" not in report:
        pytest.skip("ml_models/fever_eval.json has no dev results")
    search = report["comparisons"]["dev:1.1 vs dev:1.0, number check off"]["macro_f1"]["difference"]
    assert config.SEARCH == ("subject" if search > 0.01 else "terms")
    chosen = "dev:1.1" if config.SEARCH == "subject" else "dev:1.0"
    fired = report["analysis"][chosen]["number_check"]
    assert config.NUMBER_CHECK == (
        "decide" if fired["fired"] >= 10 and fired["precision"] >= 0.8 else "show")
    tuning = report["tuning"]
    assert tuning["run"] == chosen
    best = tuning["best"]
    assert (config.T_SUPPORT, config.T_CONTRADICT) == (best["support"], best["contradict"])
    # The relevance threshold was overridden after the tuning (config.py), and
    # the override with its scores is recorded.
    recorded = report["override"]
    assert recorded["tuned"] == best
    assert recorded["thresholds"] == {"support": config.T_SUPPORT, "contradict": config.T_CONTRADICT,
                                      "relevance": config.T_RELEVANCE}
    assert (best["relevance"], config.T_RELEVANCE) == (0.4, 0.5)
    assert config.NLI_DIR.name == "nli"  # the large model was not clearly better (plan)


class Counting(NoCache):
    stored = 0


def test_a_pipeline_record_keeps_what_the_offline_parts_need(monkeypatch):
    monkeypatch.setattr(config, "NUMBER_CHECK", "decide")
    pages = {"Mount Everest": "Mount Everest is Earth's highest mountain. " + EVEREST}
    retriever = TracingRetriever(FakeEmbedder(), client=mock_client(wikipedia_handler(pages)),
                                 cache=NoCache(), factcheck_key="", wikipedia_interval=0)
    checker = ClaimChecker(FakeNli(), retriever, thresholds=Thresholds(0.5, 0.7, 0.1))
    fever_row = {"id": 5, "label": "REFUTES", "claim": "Mount Everest is 6,120 metres tall.",
                 "evidence": [[[1, 2, "Mount_Everest", 0]]]}
    record = ef.pipeline_record(fever_row, checker, Counting())
    assert record["verdict"] == CONTRADICTED  # by the number check: the fake NLI model is neutral
    assert (record["gold_pages"], record["gold_found"], record["gold_in_evidence"]) == (
        ["Mount Everest"], True, True)
    assert record["page_read"] == "Mount Everest"
    assert record["searches"] == ["Mount Everest"]
    checked = [e for e in record["evidence"] if e["number_check"]]
    assert checked and checked[0]["number_check"]["decides"] is True
    run_ = {"versions": {"thresholds": {"support": 0.5, "contradict": 0.7, "relevance": 0.1},
                         "number_check": "decide"}, "records": [record]}
    assert ef.analyze(run_)["replay_mismatches"] == 0


@pytest.mark.parametrize("args", [["--part", "tune", "--run", "test:1.1"]])
def test_thresholds_are_never_tuned_on_test_runs(monkeypatch, tmp_path, args):
    path = tmp_path / "fever.json"
    ef.save_results({"pipeline": {"test:1.1": run()}}, path)
    monkeypatch.setattr(ef, "RESULTS_PATH", path)
    monkeypatch.setattr(ef, "load_results", lambda p=path: json.loads(path.read_text(encoding="utf-8")))
    monkeypatch.setattr("sys.argv", ["eval_fever", *args])
    with pytest.raises(SystemExit, match="dev runs only"):
        ef.main()


# --- Sentence gate --------------------------------------------------------------------

TOWER = "Eiffel Tower"
BUILT = "The Eiffel Tower was completed in 1889."
OPENED = "The tower opened to the public in 1889."
DISMANTLING = "It was slated for dismantling in 1909."
WRONG_YEAR = "The Eiffel Tower was completed in 1923."
SENTENCE_NLI = FakeNli({
    (f"{TOWER}: {DISMANTLING}", BUILT): (0.05, 0.75, 0.2),  # alone, the later year does not contradict
    (f"{TOWER}: {OPENED}", WRONG_YEAR): (0.01, 0.02, 0.97),
})
GATE_RECORDS = [
    # a true claim contradicted by a passage only as a whole: the gate removes it
    {"id": 1, "label": "SUPPORTS", "claim": BUILT,
     "evidence": [row(f"{OPENED} {DISMANTLING}", 0.8, 0.02, 0.95, TOWER)]},
    # a false claim contradicted by one of the sentences: kept
    {"id": 2, "label": "REFUTES", "claim": WRONG_YEAR,
     "evidence": [row(f"{OPENED} {DISMANTLING}", 0.8, 0.01, 0.98, TOWER)]},
    # no passage contradicts: nothing is scored
    {"id": 3, "label": "NOT ENOUGH INFO", "claim": "Paris has 9 bridges.",
     "evidence": [row("Paris has many bridges over the Seine.", 0.7, 0.3, 0.2, "Paris")]},
]


def test_passages_are_split_into_titled_sentences():
    assert ef.passage_sentences(TOWER, f"{OPENED} {DISMANTLING}") == [f"{TOWER}: {OPENED}", f"{TOWER}: {DISMANTLING}"]


def test_the_sentence_gate_keeps_only_contradictions_a_sentence_carries():
    nli = FakeNli(SENTENCE_NLI.table)
    gate_run = {**run(), "records": GATE_RECORDS}
    result = ef.sentence_gate(gate_run, nli, Thresholds(0.8, 0.9, 0.5))
    assert result["passages_scored"] == 2 and result["sentence_pairs"] == 4  # only contradicting passages
    assert [c["id"] for c in result["changes"]] == [1]
    change = result["changes"][0]
    assert (change["served"], change["gated"]) == (CONTRADICTED, NOT_ENOUGH_EVIDENCE)
    assert change["passages"][0]["sentence_contradiction"] == 0.2
    assert result["served"]["wrong_contradicted"] == 1 and result["gated"]["wrong_contradicted"] == 0
    assert result["fewer_wrong_contradicted"] == 1
    assert result["vs_served"]["changed"] == {"better": 0, "worse": 0, "wrong to wrong": 1}
    assert result["adopted"] is False  # fewer than 5 wrong CONTRADICTED removed
    assert GATE_RECORDS[0]["evidence"][0]["contradiction"] == 0.95  # the stored run is not changed


def test_the_news_review_context_counts_kept_contradictions_by_mark(tmp_path):
    sheet = tmp_path / "review.csv"
    sheet.write_text(
        "review_id;checked;verdict;evidence_title;evidence_text;p_contradicts;mark\n"
        f"R1;{BUILT};CONTRADICTED;{TOWER};{OPENED} {DISMANTLING};0.95;wrong\n"
        f"R2;{WRONG_YEAR};CONTRADICTED;{TOWER};{OPENED};0.98;correct\n"
        f"R3;{BUILT};SUPPORTED;{TOWER};{OPENED};0.01;correct\n",
        encoding="utf-8")
    context = ef.review_context(FakeNli(SENTENCE_NLI.table), 0.9, sheet)
    assert context["by_mark"] == {"correct": {"verdicts": 1, "kept": 1}, "wrong": {"verdicts": 1, "kept": 0}}
    assert ef.review_context(FakeNli(), 0.9, tmp_path / "missing.csv") is None


def test_the_sentence_gate_is_scored_on_test_only_after_dev_adopts_it(monkeypatch, tmp_path):
    path = tmp_path / "fever.json"
    ef.save_results({"pipeline": {ef.run_key("test"): run()},
                     "sentence_gate": {"dev": {"adopted": False}}}, path)
    monkeypatch.setattr(ef, "RESULTS_PATH", path)
    monkeypatch.setattr(ef, "load_results", lambda p=path: json.loads(path.read_text(encoding="utf-8")))
    monkeypatch.setattr("sys.argv", ["eval_fever", "--part", "sentences", "--split", "test"])
    with pytest.raises(SystemExit, match="only after dev adopts"):
        ef.main()


def test_the_stored_sentence_gate_decision_follows_its_rule():
    gate = ef.load_results().get("sentence_gate")
    if gate is None:
        pytest.skip("the sentence part has not been run")
    dev = gate["dev"]
    override = ef.load_results()["override"]["dev"]["summary"]
    # the served replay is the override's dev replay (config's thresholds)
    assert (dev["served"]["macro_f1"], dev["served"]["wrong_contradicted"]) == (
        override["macro_f1"], override["wrong_contradicted"])
    assert dev["adopted"] == (dev["fewer_wrong_contradicted"] >= ef.SENTENCE_GATE["min_fewer_wrong_contradicted"]
                              and dev["macro_f1_drop"] <= ef.SENTENCE_GATE["max_macro_f1_drop"])
    assert dev["adopted"] or "test" not in gate  # test only after dev adopts it



# --- Subject gate ---------------------------------------------------------------------


@pytest.mark.parametrize(("title", "claim", "names", "title_words"), [
    ("Mount Everest", "Mount Everest is 6,120 metres tall.", True, True),
    ("Pirates of the Caribbean", "Pirates of the Caribbean has only 1 version.", False, True),
    ("Kim Jong Il", "Kim Jong-il was proclaimed Eternal Chairman.", False, True),
    ("Walker (surname)", "Andrew Kevin Walker was born in 1864.", False, True),
    ("Calcaneal spur", "Calcaneal spurs are only detected by audio techniques.", False, True),
    ("Aaron L. Brody", "Nicholas Brody was born in 1963.", False, False),
    ("Paris", "the economy grew 3.8 percent last year", None, False),
])
def test_a_page_is_on_the_claims_subject(title, claim, names, title_words):
    assert ef.on_subject_page(title, claim, "names") is names
    assert ef.on_subject_page(title, claim, "title_words") is title_words


SUBJECT_RECORDS = [
    # a true claim contradicted by a page about someone else: the gate removes it
    {"id": 1, "label": "SUPPORTS", "claim": "Nicholas Brody was born in 1971.",
     "evidence": [row("Aaron L. Brody was born in 1963.", 0.7, 0.01, 0.97, "Aaron L. Brody")]},
    # a false claim contradicted by its subject's page: kept
    {"id": 2, "label": "REFUTES", "claim": "Mount Everest is 6,120 metres tall.",
     "evidence": [row(EVEREST, 0.7, 0.01, 0.97)]},
]


def test_the_subject_gate_keeps_contradictions_from_the_subjects_page():
    result = ef.subject_gate({**run(), "records": SUBJECT_RECORDS}, Thresholds(0.8, 0.9, 0.5), "title_words")
    assert [c["id"] for c in result["changes"]] == [1]
    assert result["changes"][0]["passages"][0]["subject_page"] is False
    assert result["fewer_wrong_contradicted"] == 1 and result["match"] == "title_words"
    assert result["adopted"] is ef.subject_adopted(result)
    assert SUBJECT_RECORDS[0]["evidence"][0]["contradiction"] == 0.97  # the stored run is not changed


def test_subject_adoption_rule():
    assert ef.subject_adopted({"macro_f1_drop": -0.012, "fewer_wrong_contradicted": 0})
    assert not ef.subject_adopted({"macro_f1_drop": -0.012, "fewer_wrong_contradicted": -1})
    assert ef.subject_adopted({"macro_f1_drop": 0.009, "fewer_wrong_contradicted": 5})
    assert not ef.subject_adopted({"macro_f1_drop": 0.005, "fewer_wrong_contradicted": 4})


def test_the_subject_review_context_counts_kept_contradictions_by_mark(tmp_path):
    sheet = tmp_path / "review.csv"
    sheet.write_text(
        "review_id;checked;verdict;evidence_title;evidence_text;p_contradicts;mark\n"
        "R1;Nicholas Brody was born in 1971.;CONTRADICTED;Aaron L. Brody;x;0.97;irrelevant\n"
        "R2;Mount Everest is 6,120 metres tall.;CONTRADICTED;Mount Everest;x;0.97;correct\n",
        encoding="utf-8")
    context = ef.subject_review_context(sheet, "title_words")
    assert context["by_mark"] == {"correct": {"verdicts": 1, "kept": 1}, "irrelevant": {"verdicts": 1, "kept": 0}}


def test_the_subject_gate_is_scored_on_test_only_after_dev_adopts_it(monkeypatch, tmp_path):
    path = tmp_path / "fever.json"
    ef.save_results({"pipeline": {ef.run_key("test"): run()},
                     "subject_gate": {"dev": {"adopted": False}, "dev:title_words": {"adopted": False}}}, path)
    monkeypatch.setattr(ef, "RESULTS_PATH", path)
    monkeypatch.setattr(ef, "load_results", lambda p=path: json.loads(path.read_text(encoding="utf-8")))
    for match in ("names", "title_words"):
        monkeypatch.setattr("sys.argv", ["eval_fever", "--part", "subject", "--split", "test", "--match", match])
        with pytest.raises(SystemExit, match="only after dev adopts"):
            ef.main()


def test_the_stored_subject_gate_decisions_follow_their_rule():
    gate = ef.load_results().get("subject_gate")
    if gate is None:
        pytest.skip("the subject part has not been run")
    override = ef.load_results()["override"]["dev"]["summary"]
    for entry in ("dev", "dev:title_words"):
        dev = gate[entry]
        assert (dev["served"]["macro_f1"], dev["served"]["wrong_contradicted"]) == (
            override["macro_f1"], override["wrong_contradicted"])
        assert dev["adopted"] == ef.subject_adopted(dev)
    assert any(gate[e]["adopted"] for e in ("dev", "dev:title_words")) or not any(k.startswith("test") for k in gate)
