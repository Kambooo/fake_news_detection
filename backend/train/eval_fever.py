"""Evaluate the claim check on FEVER (Thorne et al., 2018).

Run from backend/ after python -m data.download_fever:

    python -m train.eval_fever --part oracle --split dev        # NLI step alone, gold evidence
    python -m train.eval_fever --part pipeline --split dev      # end to end, live Wikipedia
    python -m train.eval_fever --part analyze --run dev:1.1     # replays, number check (offline)
    python -m train.eval_fever --part rescore --run dev:1.1 --nli large   # another NLI model, same passages
    python -m train.eval_fever --part compare --run dev:1.1 --base dev:1.0 --numbers off
    python -m train.eval_fever --part tune --run dev:1.1        # thresholds on the dev records
    python -m train.eval_fever --part pipeline --split test     # only with the chosen settings

Writes ml_models/fever_eval.json, one section per part; each part re-reads
the file and replaces only its own entry. A pipeline run is stored under
"<split>:<version>": "1.0" with CLAIM_SEARCH=terms, CLAIM_CLEANUP=0 and
CLAIM_NUMBER_CHECK=off (module version 1.0's behaviour), "1.1" with the
switches as version 1.1 was first built (FIRST_BUILT: subject search, clean-up,
number check deciding), and "1.1+<switch>=<value>" for each switch set
otherwise. The served defaults were chosen on dev afterwards (search terms,
number check show), so the final settings are "1.1+search=terms,number_check=show".
The thresholds are not in the key: every run records them in "versions".

**Override.** The tune part chose a relevance threshold of 0.4; the served
default is 0.5 (config.T_RELEVANCE), decided on 19 December 2026 because 0.4
let through wrong verdicts on claims Wikipedia does not cover (the fictional
town of the robustness articles). FEVER test had been scored with 0.4 by then
and was replayed with 0.5 for that decision, so it is no longer untouched for
this one setting. ``--part override`` replays the served dev and test runs
with config's thresholds (offline: a threshold does not change what is
retrieved) and stores the scores under "override".

**Splits.** FEVER's shared-task development set is split in two halves,
paper_dev and paper_test (9,999 claims each, a third per label). Every
setting is chosen on a sample of paper_dev; paper_test is only scored with
the chosen settings, never used to choose. Samples are stratified by label
with a fixed seed.

**Labels.** SUPPORTS = SUPPORTED, REFUTES = CONTRADICTED, NOT ENOUGH INFO =
NOT_ENOUGH_EVIDENCE.

**Oracle.** For SUPPORTS and REFUTES claims, each gold evidence set (the
sentence text from copenlu/fever_gold_evidence, matched by FEVER id) is the
premise and the claim the hypothesis; every sentence is preceded by its
page title, because FEVER's sentences often name their subject by a pronoun
only. The served decision rule then runs as if every set were relevant
evidence. This measures the NLI model alone: the served model, the large one
(ml_models/nli_large/) and the small one (ml_models/nli_xsmall/), each if
downloaded. The served and the large model were trained on FEVER-NLI, which
is built from FEVER's training claims, so FEVER is in-domain for them and
their results are a best case; the small one never saw FEVER.

**Pipeline.** Each claim goes through retrieval, NLI and the decision rule as
in the app (check_claim, without extraction: FEVER claims are single
sentences), with live Wikipedia and the evaluation cache. FEVER's evidence
comes from the June 2017 dump, and pages have changed since, so this is not
the FEVER score of the shared task. Every claim's record keeps the pages
found, whether a gold page was among them, and the passages that reached the
NLI model with their scores, so that thresholds, another NLI model and the
number check can be compared offline on the same evidence.

**Analyze.** The decision rule run again on a run's stored scores must give
its verdicts (replay_mismatches 0); then the verdicts with the number check
off and deciding, and the claims where it found a mismatch on a relevant
passage, by label (its precision: the share of REFUTES claims).

**Rescore.** The passages a run stored, scored by another NLI model (the
retrieval does not depend on the NLI model, so this is the end-to-end result
with that model), and its time.

**Compare.** One stored run against another on the same claims: the
differences in accuracy and macro-F1 with paired bootstrap intervals, and how
many verdicts changed for the better or the worse. --numbers replays both runs
with the same number check (off, show or decide); else each run's own.

**Sentences.** A wrong CONTRADICTED verdict can come from a passage of three
sentences of which one is about something else (the Eiffel Tower's planned
dismantling). The sentence gate lets a passage
contradict a claim only if one of its sentences does too: every stored passage
whose P(contradiction) reaches T_CONTRADICT has its sentences scored alone, each
as "<page title>: <sentence>" like the oracle's premises, and its contradiction
becomes min(passage, best sentence). Offline, on a run's stored passages; the
rule and the rule for adopting it (SENTENCE_GATE) were written before the first
result, and test is scored only if dev adopts it.

**Subject.** A wrong CONTRADICTED verdict can rest on a passage about another
person or event, and 8 true dev claims end as conflicts between a
passage that supports them and one that contradicts them. The subject gate lets
a Wikipedia passage contradict a claim only if its page is about one of the
claim's names (retrieve.title_match, the number check's "on the page" test);
claims without names are unchanged. Offline, rules in SUBJECT_GATE, written
before the first result; test only if dev adopts it.

**Tune.** A grid over T_SUPPORT, T_CONTRADICT and T_RELEVANCE on the dev
records of one pipeline run, with that run's number check; the objective is
macro-F1 over the three labels, ties broken towards fewer wrong CONTRADICTED
verdicts, then towards the served defaults.
"""

import argparse
import copy
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.config import BASE_DIR, MODELS_DIR
from app.services.claims import config
from app.services.claims.cache import DiskCache
from app.services.claims.extract import sentence_tokenizer
from app.services.claims.retrieve import Evidence, Retriever, claim_subject, title_match
from app.services.claims.verify import (
    CONTRADICTED,
    NOT_ENOUGH_EVIDENCE,
    SUPPORTED,
    MODULE_VERSION,
    VERDICTS,
    VERSION_1_0,
    ClaimChecker,
    Scored,
    Thresholds,
    add_number_checks,
    decide,
    passage_stance,
    switches,
)

FEVER_DIR = BASE_DIR / "data" / "external" / "fever"
RESULTS_PATH = MODELS_DIR / "fever_eval.json"
CACHE_DIR = config.CACHE_DIR / "eval"
CACHE_MAX_AGE_DAYS = 3650
SEED = 42
# The switches as module version 1.1 was first built, before the dev results
# (the run key "1.1"; config.py's defaults now differ).
FIRST_BUILT = {"search": "subject", "cleanup": True, "number_check": "decide"}
PIPELINE_PER_LABEL = 100  # 300 claims per split: about 65 min at 10 Wikipedia requests a minute
ORACLE_PER_LABEL = 500  # SUPPORTS and REFUTES claims; no network
BOOTSTRAP = 1000
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
VERDICT_OF = {"SUPPORTS": SUPPORTED, "REFUTES": CONTRADICTED, "NOT ENOUGH INFO": NOT_ENOUGH_EVIDENCE}
NLI_MODELS = {"served": "nli", "large": "nli_large", "xsmall": "nli_xsmall"}
GRID = {
    "support": (0.4, 0.5, 0.6, 0.7, 0.8),
    "contradict": (0.5, 0.6, 0.7, 0.8, 0.9),
    "relevance": (0.3, 0.4, 0.45, 0.5, 0.55, 0.6),
}
NOTE = (
    "FEVER (Thorne et al., 2018; CC BY-SA 3.0) through the claim check (python -m train.eval_fever). "
    "Settings are chosen on a stratified sample of paper_dev only; paper_test is only scored. "
    "FEVER is in-domain for the served and the large NLI model (both trained on FEVER-NLI, built from "
    "FEVER's training claims), so these are best-case figures, not performance on news. The pipeline "
    "reads today's Wikipedia, not FEVER's 2017 dump."
)

SENTENCE_GATE = {
    "rule": ("A Wikipedia passage may contradict a claim only if one of its sentences, given as "
             "'<page title>: <sentence>', also contradicts it with P >= T_CONTRADICT: its "
             "P(contradiction) becomes min(passage, best sentence). Support, thresholds and the number "
             "check as served."),
    "adopt_if": ("Against the served replay of the same dev run (config's thresholds): wrong CONTRADICTED "
                 "verdicts fall by at least 5 and macro-F1 falls by at most 1 point. Written before the "
                 "first result; test is scored once, only if dev adopts it."),
    "min_fewer_wrong_contradicted": 5,
    "max_macro_f1_drop": 0.01,
}

SUBJECT_GATE = {
    "rule": ("A Wikipedia passage may contradict a claim only if its page title matches the claim's "
             "subject or one of its names (retrieve.title_match > 0, as the number check decides 'on the "
             "page'); a claim without names is unchanged. Support, thresholds and the number check as served."),
    "adopt_if": ("Against the served replay of the same dev run (config's thresholds): macro-F1 rises by at "
                 "least 1 point and wrong CONTRADICTED does not rise, or wrong CONTRADICTED falls by at least "
                 "5 and macro-F1 falls by at most 1 point. Written before the first result; test is scored "
                 "once, only if dev adopts it."),
    "min_macro_f1_gain": 0.01,
    "min_fewer_wrong_contradicted": 5,
    "max_macro_f1_drop": 0.01,
    "title_words_rule": ("Second variant, written after the first (match 'names') failed on dev and before "
                         "its own result: a page is on the claim's subject if every content word of its "
                         "title (qualifier in parentheses removed, hyphens split, stop words and a final "
                         "'s' ignored) is in the claim. Same adoption rule; test only if one variant is "
                         "adopted."),
}

_PTB = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "-LCB-": "{", "-RCB-": "}",
        "-COLON-": ":"}


# --- FEVER files -----------------------------------------------------------------------


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(split, directory=FEVER_DIR):
    return read_jsonl(Path(directory) / f"paper_{split}.jsonl")


def load_gold(split, directory=FEVER_DIR):
    """{FEVER id: [evidence set, ...]}, each set a list of (page, sentence text)."""
    name = {"dev": "gold_valid.jsonl", "test": "gold_test.jsonl"}[split]
    sets = {}
    for row in read_jsonl(Path(directory) / name):
        if row.get("label") not in ("SUPPORTS", "REFUTES"):
            continue  # its NOT ENOUGH INFO evidence was retrieved by a system, not annotated
        sets.setdefault(row["original_id"], []).append(
            [(page, sentence) for page, _, sentence in row["evidence"]]
        )
    return sets


def fever_title(title):
    """'Soul_Food_-LRB-film-RRB-' -> 'Soul Food (film)'."""
    for token, char in _PTB.items():
        title = title.replace(token, char)
    return title.replace("_", " ").strip()


def detokenize(text):
    """FEVER's tokenised sentences, roughly back to plain text."""
    for token, char in _PTB.items():
        text = text.replace(token, char)
    text = text.replace("`` ", '"').replace(" ''", '"').replace("``", '"').replace("''", '"')
    text = re.sub(r"\s+([,.;:!?%)\]}])", r"\1", text)
    text = re.sub(r"([(\[{$])\s+", r"\1", text)
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def gold_pages(row):
    """Titles of the pages in the claim's gold evidence (none for NOT ENOUGH INFO)."""
    pages = []
    for evidence_set in row.get("evidence") or []:
        for item in evidence_set:
            if len(item) > 2 and item[2]:
                title = fever_title(item[2])
                if title not in pages:
                    pages.append(title)
    return pages


def same_page(a, b):
    """Wikipedia titles match case-insensitively in their first letter only;
    compared case-insensitively here, which is close enough."""
    return a.casefold() == b.casefold()


def stratified_sample(rows, per_label, labels=LABELS, seed=SEED):
    """per_label claims of each label, drawn with a fixed seed, in id order."""
    rng = random.Random(seed)
    chosen = []
    for label in labels:
        pool = sorted((r for r in rows if r["label"] == label), key=lambda r: r["id"])
        chosen += rng.sample(pool, min(per_label, len(pool)))
    return sorted(chosen, key=lambda r: r["id"])


# --- Metrics -------------------------------------------------------------------------


def classification(expected, predicted, classes=VERDICTS):
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix."""
    n = len(expected)
    confusion = {e: {p: 0 for p in classes} for e in classes}
    for e, p in zip(expected, predicted):
        confusion[e][p] += 1
    per_class, f1s = {}, []
    for c in classes:
        tp = confusion[c][c]
        predicted_c = sum(confusion[e][c] for e in classes)
        actual_c = sum(confusion[c].values())
        precision = tp / predicted_c if predicted_c else 0.0
        recall = tp / actual_c if actual_c else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[c] = {"precision": round(precision, 4), "recall": round(recall, 4),
                        "f1": round(f1, 4), "n": actual_c}
        if actual_c:
            f1s.append(f1)
    correct = sum(e == p for e, p in zip(expected, predicted))
    return {
        "n": n,
        "accuracy": round(correct / n, 4) if n else None,
        "macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "per_class": per_class,
        "confusion": confusion,
    }


def macro_f1(expected, predicted, classes=VERDICTS):
    return classification(expected, predicted, classes)["macro_f1"]


def bootstrap(expected, predicted, metric, n=BOOTSTRAP, seed=SEED):
    """95% percentile interval of metric over resampled claims."""
    rng = np.random.default_rng(seed)
    expected, predicted = np.asarray(expected), np.asarray(predicted)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(expected), len(expected))
        values.append(metric(list(expected[idx]), list(predicted[idx])))
    low, high = np.percentile(values, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def paired_bootstrap(expected, first, second, metric, n=BOOTSTRAP, seed=SEED):
    """metric(second) - metric(first) on the same claims, with the 95%
    percentile interval of that difference over resampled claims."""
    rng = np.random.default_rng(seed)
    expected, first, second = np.asarray(expected), np.asarray(first), np.asarray(second)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(expected), len(expected))
        sample = list(expected[idx])
        values.append(metric(sample, list(second[idx])) - metric(sample, list(first[idx])))
    low, high = np.percentile(values, [2.5, 97.5])
    difference = metric(list(expected), list(second)) - metric(list(expected), list(first))
    return {"difference": round(float(difference), 4), "ci": [round(float(low), 4), round(float(high), 4)]}


def accuracy(expected, predicted):
    return sum(e == p for e, p in zip(expected, predicted)) / len(expected)


# --- Decisions from stored scores ------------------------------------------------------


def scored_items(evidence, thresholds, claim=None, numbers="off"):
    """Scored objects from stored evidence rows (similarity, entailment,
    contradiction); unless numbers is "off", the number check runs again on
    the stored passages, as verify.add_number_checks does in the app."""
    items = []
    for row in evidence:
        e = Evidence("wikipedia", row.get("title", ""), "", row.get("text", ""), row["similarity"])
        stance, strength = passage_stance(row["entailment"], row["contradiction"], thresholds)
        items.append(Scored(
            e, row["entailment"], row.get("neutral", 0.0), row["contradiction"],
            row["similarity"] >= thresholds.relevance, stance, strength,
        ))
    if numbers != "off":
        add_number_checks(claim, items, numbers)
    return items


def redecide(record, thresholds, numbers="off"):
    """The verdict of a stored pipeline record under other thresholds."""
    verdict, _ = decide(scored_items(record["evidence"], thresholds, record["claim"], numbers))
    return verdict


def served_settings(run):
    """(thresholds, number check) a stored pipeline run was decided with. The
    first dev:1.0 run was started while the number check was an on/off switch,
    so false there means "off"."""
    versions = run["versions"]
    t = versions["thresholds"]
    numbers = versions.get("number_check", "off")
    if isinstance(numbers, bool):
        numbers = "decide" if numbers else "off"
    return Thresholds(t["support"], t["contradict"], t["relevance"]), numbers


def oracle_verdict(scores, thresholds):
    """Served rule over gold evidence sets, each treated as relevant evidence."""
    items = []
    for entailment, neutral, contradiction in scores:
        stance, strength = passage_stance(entailment, contradiction, thresholds)
        items.append(Scored(Evidence("wikipedia", "", "", "", 1.0), entailment, neutral,
                            contradiction, True, stance, strength))
    verdict, conflict = decide(items)
    return verdict, conflict


# --- Parts ---------------------------------------------------------------------------


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_results(path=RESULTS_PATH):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {}


def save_results(updates, path=RESULTS_PATH):
    """Write updates into the results file, re-read now so that another part's
    entries written meanwhile are kept; "oracle", "pipeline", "analysis" and
    "comparisons" and the gates are updated entry by entry."""
    report = load_results(path)
    for key, value in updates.items():
        if key in ("oracle", "pipeline", "analysis", "comparisons", "sentence_gate", "subject_gate"):
            report.setdefault(key, {}).update(value)
        else:
            report[key] = value
    report["note"] = NOTE
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def oracle_premises(sample, gold):
    """[(claim row, [premise, ...])] for claims with gold evidence text."""
    pairs = []
    for row in sample:
        sets = gold.get(row["id"])
        if not sets:
            continue
        premises = [" ".join(f"{fever_title(page)}: {detokenize(sentence)}" for page, sentence in s)
                    for s in sets]
        pairs.append((row, list(dict.fromkeys(premises))))
    return pairs


def run_oracle(split, models=None, per_label=ORACLE_PER_LABEL, directory=FEVER_DIR, device=None):
    """One split (dev to choose, test only after the choice)."""
    import torch

    from app.services.claims.nli import NliModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    thresholds = Thresholds()
    gold = load_gold(split, directory)
    eligible = [r for r in load_split(split, directory) if r["id"] in gold]
    items = oracle_premises(stratified_sample(eligible, per_label, ("SUPPORTS", "REFUTES")), gold)
    pairs = [(premise, row["claim"]) for row, premises in items for premise in premises]
    section = {"created": now(), "per_label": per_label, "seed": SEED, "device": device,
               "thresholds": {"support": thresholds.support, "contradict": thresholds.contradict},
               "premise": "each gold evidence set, every sentence preceded by its page title",
               "claims": len(items), "eligible": len(eligible), "pairs": len(pairs), "models": {}}
    for key, folder in (models or NLI_MODELS).items():
        path = MODELS_DIR / folder
        if not (path / "config.json").exists():
            section["models"][key] = {"available": False}
            continue
        nli = NliModel.load(path, device=device)
        started = time.perf_counter()
        scores = nli.score(pairs)
        seconds = time.perf_counter() - started
        expected, verdicts, two_way, conflicts = [], [], [], 0
        k = 0
        for row, premises in items:
            block = scores[k:k + len(premises)]
            k += len(premises)
            verdict, conflict = oracle_verdict(block, thresholds)
            conflicts += conflict
            expected.append(VERDICT_OF[row["label"]])
            verdicts.append(verdict)
            two_way.append(SUPPORTED if block[:, 0].max() >= block[:, 2].max() else CONTRADICTED)
        decided = [(e, v) for e, v in zip(expected, verdicts) if v != NOT_ENOUGH_EVIDENCE]
        section["models"][key] = {
            "available": True,
            "model": nli.name,
            "seconds": round(seconds, 1),
            "two_way_accuracy": round(accuracy(expected, two_way), 4),
            "two_way_ci": bootstrap(expected, two_way, accuracy),
            "with_thresholds": classification(expected, verdicts),
            "decided": len(decided),
            "decided_accuracy": round(sum(e == v for e, v in decided) / len(decided), 4)
            if decided else None,
            "conflicts": conflicts,
        }
        print(f"oracle {split} {key}: two-way {section['models'][key]['two_way_accuracy']:.3f}, "
              f"decided {len(decided)}/{len(items)}, {seconds:.0f} s", flush=True)
        del nli
        if device == "cuda":
            torch.cuda.empty_cache()
    return section


def evidence_rows(scored):
    return [
        {"title": s.evidence.title, "text": s.evidence.text, "similarity": s.evidence.similarity,
         "entailment": s.entailment, "neutral": s.neutral, "contradiction": s.contradiction,
         "relevant": s.relevant, "stance": s.stance, "decisive": s.decisive,
         "number_check": s.number_check}
        for s in sorted(scored, key=lambda s: -s.evidence.similarity)
    ]


# --- The served claim check, recorded ----------------------------------------------


class CountingCache(DiskCache):
    """DiskCache that counts the answers it stores, i.e. the requests sent."""

    def __init__(self, directory, max_age_days):
        super().__init__(directory, max_age_days)
        self.stored = 0

    def set(self, key, value):
        self.stored += 1
        super().set(key, value)


class _Recorder:
    """Stands in for retrieve.Wikipedia: passes every call on and records it."""

    def __init__(self, wikipedia, retriever):
        self.inner = wikipedia
        self.retriever = retriever

    def search(self, query, deadline=None):
        pages, stale = self.inner.search(query, deadline)
        trace = self.retriever.trace
        trace["searches"].append({"query": query, "pages": [p["title"] for p in pages], "stale": stale})
        trace["texts"] += [{"title": p["title"], "part": "introduction", "text": p["text"]} for p in pages]
        return pages, stale

    def page(self, title, deadline=None):
        page, stale = self.inner.page(title, deadline)
        trace = self.retriever.trace
        trace["page_read"] = {"title": title, "found": page is not None, "stale": stale}
        if page is not None:
            trace["texts"].append({"title": page["title"], "part": "full page", "text": page["text"]})
        return page, stale


class TracingRetriever(Retriever):
    """The served Retriever, plus a record of what it searched, read and ranked
    for the last claim (self.trace)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wikipedia = _Recorder(self.wikipedia, self)
        self.trace = self._empty()

    @staticmethod
    def _empty():
        return {"searches": [], "page_read": None, "texts": [], "candidates": []}

    def retrieve(self, text, deadline=None, informal=False):
        self.trace = self._empty()
        return super().retrieve(text, deadline, informal)

    def _wikipedia(self, text, plan, result, deadline):
        passages = super()._wikipedia(text, plan, result, deadline)
        self.trace["candidates"] = passages  # _rank sets their similarity
        return passages


def make_checker(budget_s, cache_dir=CACHE_DIR, cache_max_age_days=CACHE_MAX_AGE_DAYS):
    """The served claim check with a recording retriever and a request-counting cache."""
    import torch

    from app.services.claims.nli import Embedder, NliModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = CountingCache(cache_dir, cache_max_age_days)
    retriever = TracingRetriever(Embedder.load(device=device), cache=cache)
    checker = ClaimChecker(NliModel.load(config.NLI_DIR, device=device), retriever, budget_s=budget_s)
    settings = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "wikipedia_interval_s": config.WIKIPEDIA_INTERVAL_S,
        "user_agent_has_contact": config.USER_AGENT_HAS_CONTACT,
        "factcheck": retriever.factcheck is not None,
        "budget_s": budget_s,
        "cache": Path(cache_dir).relative_to(config.BASE_DIR).as_posix(),
        "cache_max_age_days": cache_max_age_days,
    }
    return checker, cache, settings


def pipeline_record(row, checker, cache):
    """Check one FEVER claim end to end and keep what offline analysis needs."""
    started, before = time.perf_counter(), cache.stored
    retrieval, scored, verdict, conflict = checker.check_claim(row["claim"])
    trace = getattr(checker.retriever, "trace", {}) or {}
    found = list(dict.fromkeys(t for s in trace.get("searches", []) for t in s["pages"]))
    gold = gold_pages(row)
    titles_in_evidence = {s.evidence.title for s in scored}
    return {
        "id": row["id"],
        "label": row["label"],
        "claim": row["claim"],
        "verdict": verdict,
        "conflict": conflict,
        "query": retrieval.query,
        "searches": [s["query"] for s in trace.get("searches", [])],
        "pages": found,
        "page_read": (trace.get("page_read") or {}).get("title"),
        "gold_pages": gold,
        "gold_found": any(same_page(g, p) for g in gold for p in found) if gold else None,
        "gold_in_evidence": any(same_page(g, t) for g in gold for t in titles_in_evidence) if gold else None,
        "evidence": evidence_rows(scored),
        "warnings": retrieval.warnings,
        "seconds": round(time.perf_counter() - started, 2),
        "requests": cache.stored - before,
    }


def summarize_pipeline(records, thresholds=None, numbers="off"):
    """Scores of stored records, as decided (thresholds None) or re-decided."""
    expected = [VERDICT_OF[r["label"]] for r in records]
    verdicts = [r["verdict"] if thresholds is None else redecide(r, thresholds, numbers) for r in records]
    result = classification(expected, verdicts)
    result["accuracy_ci"] = bootstrap(expected, verdicts, accuracy)
    result["macro_f1_ci"] = bootstrap(expected, verdicts, macro_f1)
    verifiable = [r for r in records if r.get("gold_pages")]
    if verifiable:
        result["retrieval"] = {
            "claims_with_gold_pages": len(verifiable),
            "gold_page_found": round(sum(bool(r["gold_found"]) for r in verifiable) / len(verifiable), 4),
            "gold_page_in_evidence": round(
                sum(bool(r["gold_in_evidence"]) for r in verifiable) / len(verifiable), 4),
        }
    wrong_contradicted = sum(e != CONTRADICTED and v == CONTRADICTED for e, v in zip(expected, verdicts))
    result["wrong_contradicted"] = wrong_contradicted
    # Wikipedia searches per claim (each claim also reads one page in full);
    # requests depend on what earlier runs left in the cache, searches do not.
    result["searches_per_claim"] = round(float(np.mean([len(r.get("searches", [])) for r in records])), 3)
    if thresholds is None:
        result["conflicts"] = sum(r["conflict"] for r in records)
        result["mean_seconds"] = round(float(np.mean([r["seconds"] for r in records])), 2)
        result["requests"] = sum(r["requests"] for r in records)
    return result


def run_pipeline(split, per_label=PIPELINE_PER_LABEL, directory=FEVER_DIR, limit=None):
    sample = stratified_sample(load_split(split, directory), per_label)
    if limit:
        sample = sample[:limit]
    checker, cache, settings = make_checker(3600)
    records = []
    for i, row in enumerate(sample, 1):
        record = pipeline_record(row, checker, cache)
        records.append(record)
        print(f"{i:>3}/{len(sample)} {row['label'][:4]} -> {record['verdict'][:4]}"
              f"{' gold page found' if record['gold_found'] else ''}  {row['claim'][:70]}", flush=True)
    return {
        "created": now(),
        "split": split,
        "per_label": per_label,
        "seed": SEED,
        "versions": checker.versions(),
        "settings": settings,
        "summary": summarize_pipeline(records),
        "records": records,
    }


def number_check_summary(records, thresholds):
    """The claims where the number check finds a mismatch on a relevant passage."""
    fired = []
    for r in records:
        items = scored_items(r["evidence"], thresholds, r["claim"], "decide")
        hits = [s.number_check for s in items if s.number_check and s.number_check["decides"]]
        if hits:
            fired.append({"id": r["id"], "label": r["label"], "claim": r["claim"], "check": hits[0]})
    by_label = Counter(f["label"] for f in fired)
    return {
        "fired": len(fired),
        "by_label": {label: by_label[label] for label in LABELS},
        "precision": round(by_label["REFUTES"] / len(fired), 4) if fired else None,
        "claims": fired,
    }


def analyze(run):
    """Replays of one stored pipeline run (offline)."""
    records = run["records"]
    thresholds, numbers = served_settings(run)
    mismatches = sum(redecide(r, thresholds, numbers) != r["verdict"] for r in records)
    return {
        "created": now(),
        "thresholds": vars(thresholds),
        "number_check_served": numbers,
        "replay_mismatches": mismatches,  # 0: the offline rule gives the run's verdicts
        "number_check_off": summarize_pipeline(records, thresholds, "off"),
        "number_check_decides": summarize_pipeline(records, thresholds, "decide"),
        "number_check": number_check_summary(records, thresholds),
    }


def rescore(run, model_key, device=None):
    """The run's stored passages scored by another NLI model, re-decided with
    the run's thresholds and number check."""
    import torch

    from app.services.claims.nli import NliModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = MODELS_DIR / NLI_MODELS[model_key]
    if not (path / "config.json").exists():
        raise SystemExit(f"{path} is missing: python -m data.download_claim_models")
    nli = NliModel.load(path, device=device)
    records = copy.deepcopy(run["records"])
    pairs = [(e["text"], r["claim"]) for r in records for e in r["evidence"]]
    started = time.perf_counter()
    scores = nli.score(pairs) if pairs else []
    seconds = time.perf_counter() - started
    thresholds, numbers = served_settings(run)
    k = 0
    for r in records:
        for e in r["evidence"]:
            e["entailment"], e["neutral"], e["contradiction"] = (round(float(x), 4) for x in scores[k])
            k += 1
        items = scored_items(r["evidence"], thresholds, r["claim"], numbers)
        r["verdict"], r["conflict"] = decide(items)
        for e, s in zip(r["evidence"], items):
            e.update(relevant=s.relevant, stance=s.stance, decisive=s.decisive, number_check=s.number_check)
    versions = {**run["versions"], "nli_model": nli.name}
    return {
        "created": now(), "split": run["split"], "per_label": run["per_label"], "seed": run["seed"],
        "rescored_from": run["versions"]["nli_model"], "device": device, "pairs": len(pairs),
        "nli_seconds": round(seconds, 1), "versions": versions, "settings": run.get("settings"),
        "summary": summarize_pipeline(records), "records": records,
    }


def passage_sentences(title, text):
    """The sentences of a passage, each preceded by its page title."""
    return [f"{title}: {text[s:e]}" for s, e in sentence_tokenizer().span_tokenize(text)]


def sentence_scores(records, nli, threshold):
    """A copy of records in which every evidence row whose P(contradiction)
    reaches threshold has sentence_contradiction, the highest P(contradiction)
    of its sentences alone (others: None); and the number of pairs scored."""
    records = copy.deepcopy(records)
    pairs, spans = [], []
    for r in records:
        for e in r["evidence"]:
            e["sentence_contradiction"] = None
            if e["contradiction"] >= threshold:
                sentences = passage_sentences(e.get("title", ""), e["text"])
                spans.append((e, len(pairs), len(pairs) + len(sentences)))
                pairs += [(sentence, r["claim"]) for sentence in sentences]
    scores = nli.score(pairs) if pairs else []
    for e, start, end in spans:
        e["sentence_contradiction"] = round(max((float(scores[k][2]) for k in range(start, end)),
                                                default=0.0), 4)
    return records, len(pairs)


def gate_contradictions(records):
    """records with each scored passage's P(contradiction) = min(passage, best sentence)."""
    gated = copy.deepcopy(records)
    for r in gated:
        for e in r["evidence"]:
            if e.get("sentence_contradiction") is not None:
                e["contradiction"] = min(e["contradiction"], e["sentence_contradiction"])
    return gated


def verdict_changes(expected, first, second):
    """Paired differences of second minus first and the verdicts that changed."""
    changed = Counter()
    for e, x, y in zip(expected, first, second):
        if x != y:
            changed["better" if y == e else "worse" if x == e else "wrong to wrong"] += 1
    return {
        "accuracy": paired_bootstrap(expected, first, second, accuracy),
        "macro_f1": paired_bootstrap(expected, first, second, macro_f1),
        "changed": {k: changed[k] for k in ("better", "worse", "wrong to wrong")},
    }


def gate_experiment(scored, gated, thresholds, numbers, gate_field):
    """Served replay of scored against gated (the same records with a gate on
    their contradictions): summaries, paired differences, changed verdicts."""
    expected = [VERDICT_OF[r["label"]] for r in scored]
    before = [redecide(r, thresholds, numbers) for r in scored]
    after = [redecide(r, thresholds, numbers) for r in gated]
    served = summarize_pipeline(scored, thresholds, numbers)
    result = summarize_pipeline(gated, thresholds, numbers)
    changes = []
    for r, x, y in zip(scored, before, after):
        if x != y:
            gate = [e for e in r["evidence"] if e.get(gate_field) is not None]
            changes.append({
                "id": r["id"], "label": r["label"], "claim": r["claim"], "served": x, "gated": y,
                "passages": [{"title": e["title"], "similarity": e["similarity"],
                              "contradiction": e["contradiction"], gate_field: e[gate_field]}
                             for e in gate],
            })
    fewer_wrong = served["wrong_contradicted"] - result["wrong_contradicted"]
    return {
        "created": now(), "thresholds": vars(thresholds), "number_check": numbers,
        "served": served, "gated": result,
        "vs_served": verdict_changes(expected, before, after),
        "fewer_wrong_contradicted": fewer_wrong,
        "macro_f1_drop": round(served["macro_f1"] - result["macro_f1"], 4),
        "changes": changes,
    }


def sentence_gate(run, nli, thresholds):
    """The sentence gate on one stored run, against its replay with thresholds
    (the run's own number check); records the decision by SENTENCE_GATE."""
    _, numbers = served_settings(run)
    started = time.perf_counter()
    scored, pairs = sentence_scores(run["records"], nli, thresholds.contradict)
    seconds = time.perf_counter() - started
    result = gate_experiment(scored, gate_contradictions(scored), thresholds, numbers,
                             "sentence_contradiction")
    result.update(
        split=run.get("split"), nli_model=nli.name, sentence_pairs=pairs, nli_seconds=round(seconds, 1),
        passages_scored=sum(e["sentence_contradiction"] is not None for r in scored for e in r["evidence"]),
        adopted=(result["fewer_wrong_contradicted"] >= SENTENCE_GATE["min_fewer_wrong_contradicted"]
                 and result["macro_f1_drop"] <= SENTENCE_GATE["max_macro_f1_drop"] + 1e-9),
    )
    return result


def _stems(text):
    """Content words, hyphens split, possessive and final "s" removed."""
    from app.services.claims.retrieve import STOP_WORDS, words

    out = set()
    for w in words(text.replace("-", " ")):
        w = re.sub(r"'s$", "", w.lower())
        if w not in STOP_WORDS:
            out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


def on_subject_page(title, claim, match="names"):
    """Whether a page is about the claim's subject; None if it cannot be told
    (the subject gate leaves the passage unchanged). match "names": the title
    matches the claim's subject or one of its names (retrieve.title_match);
    "title_words": every content word of the title is in the claim."""
    if match == "title_words":
        title_words = _stems(re.sub(r"\s*\([^)]*\)\s*$", "", title))
        return title_words <= _stems(claim) if title_words else None
    subject, names = claim_subject(claim)
    candidates = [n for n in (subject, *names) if n]
    if not candidates:
        return None
    return any(title_match(title, n) for n in candidates)


def subject_gate_records(records, match="names"):
    """A copy of records in which each evidence row has subject_page, and a
    passage that is not on the claim's subject's page cannot contradict it."""
    gated = copy.deepcopy(records)
    for r in gated:
        for e in r["evidence"]:
            e["subject_page"] = on_subject_page(e.get("title", ""), r["claim"], match)
            if e["subject_page"] is False:
                e["contradiction"] = 0.0
    return gated


def subject_adopted(result):
    gain = -result["macro_f1_drop"]
    fewer = result["fewer_wrong_contradicted"]
    return ((gain >= SUBJECT_GATE["min_macro_f1_gain"] - 1e-9 and fewer >= 0)
            or (fewer >= SUBJECT_GATE["min_fewer_wrong_contradicted"]
                and result["macro_f1_drop"] <= SUBJECT_GATE["max_macro_f1_drop"] + 1e-9))


def subject_gate(run, thresholds, match="names"):
    """The subject gate on one stored run, against its replay with thresholds."""
    _, numbers = served_settings(run)
    marked = copy.deepcopy(run["records"])
    for r in marked:
        for e in r["evidence"]:
            e["subject_page"] = on_subject_page(e.get("title", ""), r["claim"], match)
    result = gate_experiment(marked, subject_gate_records(run["records"], match), thresholds, numbers,
                             "subject_page")
    result.update(split=run.get("split"), match=match, adopted=subject_adopted(result))
    return result


def compare(base, run, numbers=None):
    """run minus base on the claims both scored: accuracy and macro-F1 with
    paired bootstrap intervals, and how many verdicts changed for the better or
    the worse. Verdicts are replayed with each run's thresholds and number
    check, or with the number check given (the same for both)."""
    def verdicts(r):
        thresholds, served = served_settings(r)
        return {x["id"]: redecide(x, thresholds, numbers or served) for x in r["records"]}

    first, second = verdicts(base), verdicts(run)
    labels = {r["id"]: r["label"] for r in run["records"]}
    ids = [i for i in second if i in first]
    expected = [VERDICT_OF[labels[i]] for i in ids]
    a, b = [first[i] for i in ids], [second[i] for i in ids]
    changed = Counter()
    for e, x, y in zip(expected, a, b):
        if x != y:
            changed["better" if y == e else "worse" if x == e else "wrong to wrong"] += 1
    return {
        "created": now(),
        "claims": len(ids),
        "number_check": numbers or "as served",
        "accuracy": paired_bootstrap(expected, a, b, accuracy),
        "macro_f1": paired_bootstrap(expected, a, b, macro_f1),
        "changed": {k: changed[k] for k in ("better", "worse", "wrong to wrong")},
    }


def tune(records, grid=GRID, defaults=None, numbers="off"):
    """The thresholds with the best macro-F1 on records; ties: fewer wrong
    CONTRADICTED, then closest to the served defaults."""
    defaults = defaults or Thresholds()
    expected = [VERDICT_OF[r["label"]] for r in records]
    rows = []
    for support in grid["support"]:
        for contradict in grid["contradict"]:
            for relevance in grid["relevance"]:
                t = Thresholds(support, contradict, relevance)
                verdicts = [redecide(r, t, numbers) for r in records]
                wrong_c = sum(e != CONTRADICTED and v == CONTRADICTED for e, v in zip(expected, verdicts))
                distance = (abs(support - defaults.support) + abs(contradict - defaults.contradict)
                            + abs(relevance - defaults.relevance))
                rows.append({"support": support, "contradict": contradict, "relevance": relevance,
                             "macro_f1": round(macro_f1(expected, verdicts), 4),
                             "accuracy": round(accuracy(expected, verdicts), 4),
                             "wrong_contradicted": wrong_c, "_distance": distance})
    best = sorted(rows, key=lambda r: (-r["macro_f1"], r["wrong_contradicted"], r["_distance"]))[0]
    for r in rows:
        r.pop("_distance")
    return best, rows


OVERRIDE_REASON = (
    "Relevance 0.5 instead of the tuned 0.4, decided on 19 December 2026: at 0.4, 7 of 40 claims about "
    "a fictional town got a verdict, all wrong (version 1.0: 1). FEVER test had already been scored "
    "with 0.4 and was replayed with 0.5 before the decision, so test is not untouched for it."
)


def override(run, base, thresholds):
    """A stored run re-decided with other thresholds (its number check kept),
    and compared with the run as stored and with base (version 1.0)."""
    replay = copy.deepcopy(run)
    replay["versions"]["thresholds"] = vars(thresholds)
    _, numbers = served_settings(run)
    return {
        "summary": summarize_pipeline(replay["records"], thresholds, numbers),
        "vs_stored": compare(run, replay),
        "vs_1.0": compare(base, replay),
    }


def pipeline_version():
    """"1.0" when the switches give back version 1.0 (VERSION_1_0), else the
    module version, followed by the switches that differ from FIRST_BUILT."""
    current = switches()
    if current == VERSION_1_0:
        return "1.0"
    changed = [f"{k}={v}" for k, v in current.items() if v != FIRST_BUILT[k]]
    return MODULE_VERSION + ("" if not changed else "+" + ",".join(changed))


def run_key(split, version=None):
    return f"{split}:{version or pipeline_version()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("oracle", "pipeline", "analyze", "rescore", "compare", "tune",
                                           "override", "sentences", "subject"),
                        required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, help="first N sampled claims only (trial; saves nothing)")
    parser.add_argument("--run", help="a stored pipeline run for analyze, rescore and tune, e.g. dev:1.1 "
                                      "(default: --split with the current settings)")
    parser.add_argument("--nli", choices=tuple(NLI_MODELS), default="large", help="rescore: the NLI model")
    parser.add_argument("--base", help="compare: the stored run to compare --run with")
    parser.add_argument("--match", choices=("names", "title_words"), default="names",
                        help="subject: how a page is matched with the claim's subject")
    parser.add_argument("--numbers", choices=("off", "show", "decide"),
                        help="compare: replay both runs with this number check")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # claims such as "Ríos" on a cp1251 console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.part == "oracle":
        result = run_oracle(args.split)
        save_results({"oracle": {args.split: result}})
    elif args.part == "pipeline":
        result = run_pipeline(args.split, limit=args.limit)
        print(json.dumps(result["summary"], indent=2))
        if args.limit:
            print("Trial run (--limit): nothing saved.")
            return
        save_results({"pipeline": {run_key(args.split): result}})
    elif args.part == "override":
        report, thresholds = load_results(), Thresholds()
        result = {"created": now(), "reason": OVERRIDE_REASON, "thresholds": vars(thresholds),
                  "tuned": report["tuning"]["best"]}
        for split in ("dev", "test"):
            runs = report.get("pipeline", {})
            if run_key(split) not in runs or f"{split}:1.0" not in runs:
                raise SystemExit(f"No pipeline runs {run_key(split)!r} and {split}:1.0 in {RESULTS_PATH}.")
            result[split] = {"run": run_key(split),
                             **override(runs[run_key(split)], runs[f"{split}:1.0"], thresholds)}
            print(split, json.dumps({k: v for k, v in result[split].items() if k != "summary"}))
        save_results({"override": result})
    elif args.part == "subject":
        report, key = load_results(), run_key(args.split)
        run = report.get("pipeline", {}).get(key)
        if run is None:
            raise SystemExit(f"No pipeline run {key!r} in {RESULTS_PATH}.")
        done = report.get("subject_gate", {})
        entry = args.split if args.match == "names" else f"{args.split}:{args.match}"
        dev_entry = "dev" if args.match == "names" else f"dev:{args.match}"
        if args.split == "test" and not done.get(dev_entry, {}).get("adopted"):
            raise SystemExit("Test is scored only after dev adopts the subject gate.")
        if args.split == "test" and any(k.startswith("test") for k in done):
            raise SystemExit("The subject gate was already scored on test; it is scored once.")
        result = {"run_key": key, **subject_gate(run, Thresholds(), args.match)}
        print(json.dumps({k: v for k, v in result.items()
                          if k not in ("served", "gated", "changes")}, indent=2))
        save_results({"subject_gate": {**SUBJECT_GATE, entry: result}})
    elif args.part == "sentences":
        report, key = load_results(), run_key(args.split)
        run = report.get("pipeline", {}).get(key)
        if run is None:
            raise SystemExit(f"No pipeline run {key!r} in {RESULTS_PATH}.")
        done = report.get("sentence_gate", {})
        if args.split == "test" and not done.get("dev", {}).get("adopted"):
            raise SystemExit("Test is scored only after dev adopts the sentence gate.")
        if args.split == "test" and "test" in done:
            raise SystemExit("The sentence gate was already scored on test; it is scored once.")
        import torch

        from app.services.claims.nli import NliModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        nli = NliModel.load(MODELS_DIR / NLI_MODELS["served"], device=device)
        result = {"run_key": key, **sentence_gate(run, nli, Thresholds())}
        print(json.dumps({k: v for k, v in result.items()
                          if k not in ("served", "gated", "changes")}, indent=2))
        save_results({"sentence_gate": {**SENTENCE_GATE, args.split: result}})
    else:
        key = args.run or run_key(args.split)
        run = load_results().get("pipeline", {}).get(key)
        if run is None:
            raise SystemExit(f"No pipeline run {key!r} in {RESULTS_PATH}.")
        if args.part == "analyze":
            result = analyze(run)
            print(json.dumps({k: v for k, v in result.items() if k != "number_check"}, indent=2))
            print(json.dumps({k: v for k, v in result["number_check"].items() if k != "claims"}))
            save_results({"analysis": {key: result}})
        elif args.part == "rescore":
            result = rescore(run, args.nli)
            print(json.dumps(result["summary"], indent=2))
            save_results({"pipeline": {f"{key}+nli={args.nli}": result}})
        elif args.part == "compare":
            base = load_results().get("pipeline", {}).get(args.base)
            if base is None:
                raise SystemExit(f"No pipeline run {args.base!r} in {RESULTS_PATH}.")
            if key.split(":")[0] != args.base.split(":")[0]:
                raise SystemExit("Compare runs of the same split.")
            result = compare(base, run, args.numbers)
            print(json.dumps(result, indent=2))
            name = f"{key} vs {args.base}" + (f", number check {args.numbers}" if args.numbers else "")
            save_results({"comparisons": {name: result}})
        else:
            if not key.startswith("dev:"):
                raise SystemExit("Thresholds are tuned on dev runs only.")
            thresholds, numbers = served_settings(run)
            best, rows = tune(run["records"], numbers=numbers)
            save_results({"tuning": {
                "created": now(), "run": key, "number_check": numbers,
                "grid": {k: list(v) for k, v in GRID.items()},
                "objective": "macro-F1; ties: fewer wrong CONTRADICTED, then closest to the served defaults",
                "best": best, "served": vars(thresholds),
                "served_macro_f1": summarize_pipeline(run["records"], thresholds, numbers)["macro_f1"],
                "grid_results": rows,
            }})
            print(json.dumps(best, indent=2))
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
