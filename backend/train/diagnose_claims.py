"""Trace the claim check step by step, to see where a verdict comes from.

For every sentence it says whether it became a claim, and if not, why. For
every claim it lists the search terms, each Wikipedia search with the pages it
found, the page read in full, the passages and their similarity to the claim,
the passages the NLI model scored with P(entailment), P(neutral) and
P(contradiction), and the rule or threshold that decided the verdict. It runs
the served pipeline (extract.py, retrieve.py, nli.py, verify.py) with the
served settings; only a recorder is added to the retriever, so the verdicts
are the API's.

For the fixed test articles (eval_claims.SANITY_ARTICLES: the expected verdict
of the key claim, the Wikipedia page that states the fact and a pattern for a
passage that states it) it also says where a wrong or missing verdict fails:
extraction, retrieval, the relevance filter or the NLI model. Then it tries
three what-ifs. The first scores the right page's passages that match the
fact against the claim as checked: would the relevance filter pass them, and
what does the NLI model say? The second scores the same passages against the
bare key claim. The third sends the bare key claim through retrieval and NLI.

Run from backend/; needs requirements-dl.txt, python -m data.download_claim_models
and internet access for evidence that is not cached yet:

    python -m train.diagnose_claims --text "Mount Everest is 6,120 metres tall."
    python -m train.diagnose_claims --file article.txt
    python -m train.diagnose_claims --check-id 1 2 3    # saved claim checks; compares the verdicts
    python -m train.diagnose_claims --sanity-articles   # the fixed test articles -> ml_models/claim_diagnosis.json

--text, --file and --check-id use the API's evidence cache (data/cache/), so
they show what the API answered while its entries are fresh; --sanity-articles
uses the evaluation's cache (data/cache/eval/), like eval_claims --part sanity.
A saved check whose text is one of the fixed articles is diagnosed as that
article. This is a diagnosis: the fixed articles are a test set, and nothing
here tunes a threshold or a rule.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.services.claims import config
from app.services.claims.extract import extract_claims, judge, sentence_spans
from app.services.claims.retrieve import (
    BudgetExceeded,
    Evidence,
    RetrievalError,
    Retriever,
    keywords,
    search_plan,
    split_passages,
)
from app.services.claims.verify import (
    NOT_ENOUGH_EVIDENCE,
    SUPPORTED,
    Scored,
    decide,
    passage_stance,
)
from train import eval_claims as ev
from train.common import MODELS_DIR

RESULTS_PATH = MODELS_DIR / "claim_diagnosis.json"
BUDGET_S = 3600  # per article: waits for every paced request (the API stops at config.BUDGET_S)
SHOW_CANDIDATES = 10  # candidate passages listed per claim, most similar first
TEXT_CHARS = 300  # of a passage, in the report
STAGES = ("extraction", "retrieval", "relevance filter", "NLI")
NOTE = (
    "Diagnosis of the claim check (python -m train.diagnose_claims): the served pipeline with a "
    "recorder on the retriever. For each fixed test article (eval_claims.SANITY_ARTICLES): where the "
    "key claim's verdict fails (extraction, retrieval, relevance filter, NLI), and what-ifs with the "
    "Wikipedia page that states the fact and with the bare key claim. gold_page and fact are "
    "annotations for this diagnosis only; nothing is tuned on these articles. Wikipedia changes, so "
    "a run with fresh evidence can differ."
)

# A dateline written with a hyphen ("KATHMANDU - "), which extraction keeps:
# it removes only "CITY (Reuters) -" and "CITY —" (preprocessing.py).
_HYPHEN_DATELINE = re.compile(r"^[A-Z][A-Z .,'’/]{1,40}? - ")


# --- A retriever that records what it does --------------------------------------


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

    def read_page(self, title, deadline=None):
        """A page in full, not recorded (for the what-ifs)."""
        return self.wikipedia.inner.page(title, deadline)


# --- One claim ---------------------------------------------------------------------


def _name(evidence):
    # Three decimals: two would print 0.4965 as "0.50", which reads as passing T_RELEVANCE 0.5.
    return f"'{evidence.title}' (similarity {evidence.similarity:.3f})"


def decision_rule(scored, verdict, conflict, retrieval, thresholds):
    """Which rule or threshold decided the verdict: {rule, text}, with the numbers."""
    t = thresholds
    decisive = [s for s in scored if s.decisive]
    blocked = [s for s in scored if not s.relevant and s.stance]
    below = ""
    if blocked:
        below = " Below the relevance filter, " + "; ".join(
            f"{_name(s.evidence)} would have {s.stance.lower()} it (P = {s.strength:.3f})" for s in blocked
        ) + "."
    if conflict:
        sides = "; ".join(
            f"{_name(s.evidence)} {s.stance.lower()} it (P = {s.strength:.3f})" for s in decisive
        )
        return {"rule": "conflict",
                "text": f"{NOT_ENOUGH_EVIDENCE}: conflict. Relevant evidence points both ways: {sides}."}
    if verdict != NOT_ENOUGH_EVIDENCE:
        s = decisive[0]
        if s.evidence.source == "factcheck":
            return {"rule": "fact_check",
                    "text": f"{verdict}: a fact-check by {s.evidence.publisher} rated a matching claim "
                            f"'{s.evidence.rating}', and the NLI model links it to this claim "
                            f"(P = {s.strength:.3f} >= T_SUPPORT {t.support})."}
        if verdict == SUPPORTED:
            reason = (f"P(entailment) {s.entailment:.3f} >= T_SUPPORT {t.support}, and no relevant "
                      f"passage reaches P(contradiction) >= T_CONTRADICT {t.contradict}")
        else:
            reason = (f"P(contradiction) {s.contradiction:.3f} >= T_CONTRADICT {t.contradict}, and no "
                      f"relevant passage reaches P(entailment) >= T_SUPPORT {t.support}")
        return {"rule": "support" if verdict == SUPPORTED else "contradiction",
                "text": f"{verdict}: {_name(s.evidence)} passes the relevance filter (>= "
                        f"T_RELEVANCE {t.relevance}) with {reason}.{below}"}
    if retrieval.failed:
        return {"rule": "no_evidence",
                "text": f"{NOT_ENOUGH_EVIDENCE}: no evidence could be retrieved ({'; '.join(retrieval.warnings)})."}
    if not scored:
        return {"rule": "no_evidence",
                "text": f"{NOT_ENOUGH_EVIDENCE}: nothing to score; the search found no page, or no "
                        "passage shares a word with the claim."}
    relevant = [s for s in scored if s.relevant]
    if not relevant:
        best = max(scored, key=lambda s: s.evidence.similarity)
        return {"rule": "relevance_filter",
                "text": f"{NOT_ENOUGH_EVIDENCE}: relevance filter. No passage reaches similarity "
                        f"T_RELEVANCE {t.relevance}; the closest is {_name(best.evidence)}.{below}"}
    best_e = max(relevant, key=lambda s: s.entailment)
    best_c = max(relevant, key=lambda s: s.contradiction)
    return {"rule": "no_stance",
            "text": f"{NOT_ENOUGH_EVIDENCE}: no stance. {len(relevant)} passage(s) pass the relevance "
                    f"filter, but none reaches P(entailment) >= T_SUPPORT {t.support} or "
                    f"P(contradiction) >= T_CONTRADICT {t.contradict}: the highest are P(entailment) "
                    f"{best_e.entailment:.3f} ({_name(best_e.evidence)}) and P(contradiction) "
                    f"{best_c.contradiction:.3f} ({_name(best_c.evidence)}).{below}"}


def page_counts(texts, claim):
    """Passages per page text, and how many share a word with the claim (the
    retriever keeps at most MAX_PASSAGES_PER_PAGE of those per page)."""
    claim_keywords = keywords(claim)
    rows = []
    for page in texts:
        passages = split_passages(page["text"])
        sharing = sum(bool(claim_keywords & keywords(p)) for p in passages)
        rows.append({"title": page["title"], "part": page["part"], "passages": len(passages),
                     "sharing_a_word": sharing, "kept": min(sharing, config.MAX_PASSAGES_PER_PAGE)})
    return rows


def hints(checked, plan):
    """Features of the claim and its search terms that often explain a miss."""
    found = []
    terms = plan.terms
    if _HYPHEN_DATELINE.match(checked):
        found.append("The claim starts with a dateline written with a hyphen; extraction removes only "
                     "'CITY (Reuters) -' and 'CITY —', so the place stays in the claim and in the search.")
    # A term is a run of names ("KATHMANDU Mount Everest": the hyphen of a
    # dateline is no word, so the place joins the next name).
    shouted = list(dict.fromkeys(w for t in terms for w in t.split() if w.isupper() and len(w) > 4))
    if shouted and plan.search == "terms":  # the "subject" search treats them as words
        found.append(f"All-capital words count as names in the search terms: {', '.join(shouted)}.")
    years = [t for t in terms if t.isdigit()]
    if years:
        found.append(f"The claim's year is a search term ({', '.join(years)}): the search finds only "
                     "pages that mention it.")
    return found


def evidence_row(s):
    e = s.evidence
    return {
        "source": e.source, "title": e.title, "url": e.url, "text": e.text, "similarity": e.similarity,
        "relevant": s.relevant, "entailment": s.entailment, "neutral": s.neutral,
        "contradiction": s.contradiction, "stance": s.stance, "decisive": s.decisive, "rating": e.rating,
    }


def trace_claim(checker, checked, deadline=None):
    """One claim through retrieval, NLI and the decision rule, with the record.
    Keys starting with "_" hold objects for the stage analysis, not the report."""
    plan = search_plan(checked)
    try:
        retrieval, scored, verdict, conflict = checker.check_claim(checked, deadline)
    except BudgetExceeded:
        return {"checked": checked, "query": " ".join(plan.terms), "verdict": NOT_ENOUGH_EVIDENCE,
                "conflict": False, "rule": {"rule": "time_limit", "text": "Not checked: time limit."},
                "searches": [], "page_read": None, "pages": [], "candidates": 0, "most_similar": [],
                "evidence": [], "warnings": [], "hints": [], "_ranked": []}
    trace = checker.retriever.trace
    ranked = sorted(trace["candidates"], key=lambda e: -e.similarity)
    sent = {id(s.evidence) for s in scored}
    return {
        "checked": checked,
        "query": retrieval.query,
        "searches": trace["searches"],
        "page_read": trace["page_read"],
        "pages": page_counts(trace["texts"], checked),
        "candidates": len(ranked),
        "most_similar": [
            {"rank": i, "title": e.title, "similarity": e.similarity, "to_nli": id(e) in sent,
             "text": e.text[:TEXT_CHARS]}
            for i, e in enumerate(ranked[:SHOW_CANDIDATES], 1)
        ],
        "evidence": [evidence_row(s) for s in scored],
        "verdict": verdict,
        "conflict": conflict,
        "rule": decision_rule(scored, verdict, conflict, retrieval, checker.thresholds),
        "warnings": retrieval.warnings,
        "hints": hints(checked, plan),
        "_ranked": ranked,
    }


# --- One text --------------------------------------------------------------------------


def trace_sentences(text, max_claims):
    """(extraction, rows): every sentence, checked or skipped and why, as extract_claims decides."""
    extraction = extract_claims(text, max_claims)
    chosen = {(c.start, c.end) for c in extraction.claims}
    rows, seen = [], set()
    for start, end in sentence_spans(text):
        sentence = text[start:end]
        checked, found = judge(sentence)
        row = {"sentence": sentence}
        if checked is None:
            row.update(decision="skipped", reason=found)
        else:
            key = " ".join(checked.lower().split())
            if key in seen:
                row.update(decision="skipped", reason="repeated")
            else:
                seen.add(key)
                row.update(checked=checked, signals=list(found))
                if (start, end) in chosen:
                    row["decision"] = "checked"
                else:
                    row.update(decision="not checked",
                               reason=f"more than {max_claims} check-worthy sentences; this one has "
                                      "fewer kinds of signal or comes later")
        rows.append(row)
    return extraction, rows


def diagnose(checker, text, case=None):
    """The record of one text: its sentences, its claims and, for a fixed test
    article, where the key claim fails and the what-ifs."""
    deadline = time.monotonic() + checker.budget_s
    extraction, sentences = trace_sentences(text, checker.max_claims)
    spans = sentence_spans(text)
    claims = []
    for claim in extraction.claims:
        row = {"sentence": claim.text, "signals": list(claim.signals)}
        row.update(trace_claim(checker, claim.checked, deadline))
        claims.append(row)
    report = {
        "text": text,
        "dateline_removed": text[:spans[0][0]].strip() if spans else "",
        "sentences": sentences,
        "claims": claims,
    }
    if case is not None:
        report = {"id": case["id"], "kind": case["kind"], **report}
        failure = locate_failure(case, claims, sentences, checker.thresholds)
        report["key_claim"] = failure
        if failure["stage"] is not None:
            report["what_if"] = what_ifs(checker, case, failure.get("checked"), deadline)
    return report


# --- Where a key claim fails --------------------------------------------------------


def locate_failure(case, claims, sentences, thresholds):
    """The first stage at which the key claim's verdict goes wrong.

    extraction: its sentence was not checked. retrieval: no retrieved passage
    matches the fact (the pattern case["fact"], which stands in for stating
    it), or none of those reached the NLI model. relevance filter: such a
    passage reached the NLI model below T_RELEVANCE. NLI: it passed the
    filter, and the NLI model did not decide as expected."""
    fact = re.compile(case["fact"])

    def quoted(text):
        """The words around the match, so a reader can see what the passage says."""
        m = fact.search(text)
        start, end = max(m.start() - 60, 0), min(m.end() + 60, len(text))
        return f'"{"…" if start else ""}{text[start:end]}{"…" if end < len(text) else ""}"'

    out = {"expected": case["expected"], "key_claim": case["key_claim"],
           "gold_page": case["gold_page"], "fact": case["fact"]}
    key = next((c for c in claims if case["key_phrase"] in c["sentence"]), None)
    if key is None:
        row = next((s for s in sentences if case["key_phrase"] in s["sentence"]), None)
        why = row.get("reason", row["decision"]) if row else "the key phrase is not in the text"
        return {**out, "verdict": None, "checked": None, "stage": "extraction",
                "detail": f"The key sentence was not checked ({why})."}
    out.update(verdict=key["verdict"], checked=key["checked"])
    if key["verdict"] == case["expected"]:
        return {**out, "stage": None, "detail": "Correct."}

    ranked = key["_ranked"]
    stating = [(rank, e) for rank, e in enumerate(ranked, 1) if fact.search(e.text)]
    scored = [e for e in key["evidence"] if e["source"] == "wikipedia" and fact.search(e["text"])]
    if not stating:
        titles = list(dict.fromkeys(t for s in key["searches"] for t in s["pages"]))
        where = (f"'{case['gold_page']}' was among the pages found" if case["gold_page"] in titles
                 else f"'{case['gold_page']}' was not among the pages found ({', '.join(titles) or 'none'})")
        return {**out, "stage": "retrieval",
                "detail": f"No retrieved passage matches the fact (pattern {case['fact']!r}); {where}."}
    if not scored:
        rank, best = stating[0]
        return {**out, "stage": "retrieval",
                "detail": f"Passages that match the fact were retrieved, but the most similar ranks {rank} "
                          f"of {len(ranked)} ({_name(best)}: {quoted(best.text)}); only the top "
                          f"{config.TOP_PASSAGES} reach the NLI model."}
    relevant = [e for e in scored if e["relevant"]]
    if not relevant:
        best = max(scored, key=lambda e: e["similarity"])
        return {**out, "stage": "relevance filter",
                "detail": f"The passage that matches the fact ('{best['title']}': {quoted(best['text'])}) "
                          f"reached the NLI model with similarity {best['similarity']:.3f}, below "
                          f"T_RELEVANCE {thresholds.relevance} (P(entailment) {best['entailment']:.3f}, "
                          f"P(contradiction) {best['contradiction']:.3f})."}
    want = "entailment" if case["expected"] == SUPPORTED else "contradiction"
    best = max(relevant, key=lambda e: e[want])
    needed = thresholds.support if want == "entailment" else thresholds.contradict
    detail = (f"The passage that matches the fact ('{best['title']}', similarity {best['similarity']:.3f}: "
              f"{quoted(best['text'])}) passes the relevance filter, but the NLI model gives "
              f"P({want}) {best[want]:.3f}")
    if key["conflict"]:
        detail += "; relevant evidence also points the other way (conflict)."
    elif key["verdict"] != NOT_ENOUGH_EVIDENCE:
        detail += f"; another passage decided {key['verdict']}."
    else:
        other = "contradiction" if want == "entailment" else "entailment"
        detail += f", below {needed} (and P({other}) {best[other]:.3f})."
    return {**out, "stage": "NLI", "detail": detail}


def score_passages(checker, hypothesis, passages, title):
    """passages scored against hypothesis as evidence, the most similar
    TOP_PASSAGES only, as the retriever would pass them: similarity, relevance
    filter, NLI, stance and the verdict the decision rule gives."""
    if not passages:
        return {"passages": [], "verdict": NOT_ENOUGH_EVIDENCE, "conflict": False}
    vectors = np.asarray(checker.retriever.embedder.encode([hypothesis] + passages))
    similarity = vectors[1:] @ vectors[0]
    items = sorted(
        (Evidence("wikipedia", title, "", p, round(float(s), 4)) for p, s in zip(passages, similarity)),
        key=lambda e: -e.similarity,
    )[:config.TOP_PASSAGES]
    t = checker.thresholds
    scored = []
    for e, (ent, neu, con) in zip(items, checker.nli.score([(e.text, hypothesis) for e in items])):
        stance, strength = passage_stance(float(ent), float(con), t)
        scored.append(Scored(e, round(float(ent), 4), round(float(neu), 4), round(float(con), 4),
                             e.similarity >= t.relevance, stance, strength))
    verdict, conflict = decide(scored)
    return {
        "passages": [
            {"similarity": s.evidence.similarity, "relevant": s.relevant, "entailment": s.entailment,
             "contradiction": s.contradiction, "stance": s.stance, "text": s.evidence.text[:TEXT_CHARS]}
            for s in scored
        ],
        "verdict": verdict,
        "conflict": conflict,
    }


def what_ifs(checker, case, checked, deadline=None):
    """Would the right evidence, or the bare key claim, have been decided as expected?"""
    fact = re.compile(case["fact"])
    try:
        page, _ = checker.retriever.read_page(case["gold_page"], deadline)
    except RetrievalError:
        page = None
    passages = split_passages(page["text"]) if page else []
    stating = [p for p in passages if fact.search(p)]
    gold = {"page": case["gold_page"], "found": page is not None, "passages": len(passages),
            "matching_the_fact": len(stating)}
    if checked:
        gold["as_checked"] = score_passages(checker, checked, stating, case["gold_page"])
    gold["bare_key_claim"] = score_passages(checker, case["key_claim"], stating, case["gold_page"])
    bare = trace_claim(checker, case["key_claim"], deadline)
    return {
        "gold_page": gold,
        "bare_key_claim": {k: bare[k] for k in ("checked", "query", "searches", "verdict", "conflict",
                                                  "rule", "hints")}
        | {"evidence": [{k: e[k] for k in ("title", "similarity", "relevant", "entailment", "contradiction",
                                           "stance", "decisive", "text")} for e in bare["evidence"]]},
    }


def summarize(reports):
    """Per fixed article: the stage where the key claim fails and the what-if verdicts."""
    rows = [r for r in reports if "key_claim" in r]
    stages = Counter(r["key_claim"]["stage"] or "correct" for r in rows)
    misses = []
    for r in rows:
        k = r["key_claim"]
        if k["stage"] is None:
            continue
        gold = r["what_if"]["gold_page"]
        misses.append({
            "id": r["id"], "kind": r["kind"], "expected": k["expected"], "verdict": k["verdict"],
            "stage": k["stage"],
            "gold_page_as_checked": gold.get("as_checked", {}).get("verdict"),
            "gold_page_bare_key_claim": gold["bare_key_claim"]["verdict"],
            "bare_key_claim_retrieved": r["what_if"]["bare_key_claim"]["verdict"],
        })
    return {
        "articles": len(reports),
        "key_claims": len(rows),
        "correct": stages.pop("correct", 0),
        "failed_at": {stage: stages[stage] for stage in STAGES if stages[stage]},
        "misses": misses,
    }


# --- Input, report, output -------------------------------------------------------------


def saved_checks(ids):
    """(id, article, saved results) of claim checks saved by the API (PostgreSQL, backend/.env)."""
    from app.database.db import SessionLocal
    from app.database.models import ClaimCheck

    with SessionLocal() as db:
        rows = {r.id: (r.article, r.results) for r in db.query(ClaimCheck).filter(ClaimCheck.id.in_(ids))}
    missing = [str(i) for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"No saved claim check with id {', '.join(missing)}")
    return [(i, *rows[i]) for i in ids]


def compare_with_saved(report, results):
    """Do the claims and verdicts equal those of the saved check?"""
    saved = [(c["checked"], c["verdict"]) for c in results.get("claims", [])]
    now = [(c["checked"], c["verdict"]) for c in report["claims"]]
    return {"saved_verdicts": [v for _, v in saved], "same_as_saved": saved == now}


def fixed_article(text):
    """The fixed test article with this text, if any."""
    return next((c for c in ev.SANITY_ARTICLES if c["text"] == text.strip()), None)


def public(value):
    """value without the "_" keys (objects for the stage analysis)."""
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [public(v) for v in value]
    return value


def _short(text, limit=160):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _scores(e):
    return f"P(e) {e['entailment']:.3f}  P(c) {e['contradiction']:.3f}"


def print_report(report, out=None):
    out = out or sys.stdout
    say = lambda line="": print(line, file=out)  # noqa: E731
    head = report.get("id") or "text"
    if "saved_check" in report:
        head += f" (saved check #{report['saved_check']})"
    say(f"=== {head} " + "=" * max(3, 70 - len(head)))
    if report["dateline_removed"]:
        say(f"Dateline left out of the first sentence: {report['dateline_removed']!r}")
    say(f"Sentences ({len(report['sentences'])}):")
    for i, s in enumerate(report["sentences"], 1):
        label = s["decision"] + (f" ({s['reason']})" if s.get("reason") else "")
        say(f"  {i}. {label:<24} {_short(s['sentence'], 110)}")
    for n, c in enumerate(report["claims"], 1):
        say(f"Claim {n}: {_short(c['checked'], 150)}")
        say(f"  signals: {', '.join(c['signals'])};  search terms: {c['query']!r}")
        for s in c["searches"]:
            say(f"  search {s['query']!r} -> {' | '.join(s['pages']) or 'no page'}"
                + ("  (stale cache)" if s["stale"] else ""))
        if c["page_read"]:
            say(f"  read in full: {c['page_read']['title']}" + ("" if c["page_read"]["found"] else " (missing)"))
        if c["pages"]:
            say("  passages: " + "; ".join(f"{p['title']} ({p['part']}) {p['passages']}, {p['sharing_a_word']} "
                                           f"sharing a word" for p in c["pages"]) + f"; {c['candidates']} candidates")
        if c["most_similar"]:
            say("  most similar candidates (similarity, * = scored by the NLI model):")
            for m in c["most_similar"]:
                say(f"    {m['rank']:>2}. {m['similarity']:.3f}{'*' if m['to_nli'] else ' '} {m['title']}: "
                    f"{_short(m['text'], 100)}")
        if c["evidence"]:
            say("  NLI (premise = passage, hypothesis = claim):")
            for e in c["evidence"]:
                gate = "relevant" if e["relevant"] else "below filter"
                say(f"    {e['similarity']:.3f} {gate:<12} {_scores(e)}  stance {e['stance'] or '-':<12} "
                    f"{'decisive ' if e['decisive'] else ''}{e['title']}")
        say(f"  verdict: {c['rule']['text']}")
        for h in c["hints"]:
            say(f"  hint: {h}")
        for w in c["warnings"]:
            say(f"  warning: {w}")
    if "same_as_saved" in report:
        say(f"Same claims and verdicts as the saved check: {'yes' if report['same_as_saved'] else 'NO'} "
            f"(saved: {', '.join(report['saved_verdicts'])})")
    key = report.get("key_claim")
    if key:
        say(f"Key claim {key['key_claim']!r}: expected {key['expected']}, got {key['verdict']}")
        say(f"  fails at: {key['stage'] or '- (correct)'}. {key['detail']}")
    what = report.get("what_if")
    if what:
        gold = what["gold_page"]
        say("What if:")
        say(f"  the evidence were the passages of '{gold['page']}' that match the fact "
            f"({gold['matching_the_fact']} of {gold['passages']}; the {config.TOP_PASSAGES} most similar scored):")
        for label in ("as_checked", "bare_key_claim"):
            if label not in gold:
                continue
            result = gold[label]
            say(f"    against the claim {'as checked' if label == 'as_checked' else 'reduced to the key claim'}: "
                f"{result['verdict']}{' (conflict)' if result['conflict'] else ''}")
            for p in result["passages"][:3]:
                say(f"      {p['similarity']:.3f} {'relevant' if p['relevant'] else 'below filter':<12} "
                    f"{_scores(p)}  {_short(p['text'], 90)}")
        bare = what["bare_key_claim"]
        say(f"  the bare key claim went through retrieval (search terms {bare['query']!r}): {bare['rule']['text']}")
    say()


def write(path, reports, checker, settings, requests):
    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": NOTE,
        "versions": checker.versions(),
        "settings": settings,
        "requests": requests,
        "summary": summarize(reports),
        "articles": public(reports),
    }
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="the text to check")
    source.add_argument("--file", help="a UTF-8 text file to check")
    source.add_argument("--check-id", type=int, nargs="+", help="ids of saved claim checks")
    source.add_argument("--sanity-articles", action="store_true", help="the fixed test articles")
    parser.add_argument("--out", help="also write the record as JSON (--sanity-articles: "
                                      "ml_models/claim_diagnosis.json)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.sanity_articles:
        checker, cache, settings = ev.make_checker(BUDGET_S, retriever_cls=TracingRetriever)
        items = [(None, case["text"], None) for case in ev.SANITY_ARTICLES]
        out = args.out or RESULTS_PATH
    else:
        checker, cache, settings = ev.make_checker(BUDGET_S, config.CACHE_DIR, config.CACHE_MAX_AGE_DAYS,
                                                   retriever_cls=TracingRetriever)
        out = args.out
        if args.check_id:
            items = saved_checks(args.check_id)
        else:
            text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")
            items = [(None, text.strip(), None)]

    reports = []
    for saved_id, text, saved in items:
        report = diagnose(checker, text, fixed_article(text))
        if saved_id is not None:
            report = {"saved_check": saved_id, **report, **compare_with_saved(report, saved)}
        print_report(report)
        reports.append(report)
    summary = summarize(reports)
    if summary["key_claims"]:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"{cache.stored} requests sent")
    if out:
        write(out, reports, checker, settings, cache.stored)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
