"""Evaluate the claim check (Phase 4 of docs/plan/CLAIM_CHECK_PLAN.md).

Run from backend/; needs requirements-dl.txt, python -m data.download_claim_models
and internet access for Wikipedia:

    python -m train.eval_claims --part sanity       # 40 author-written claims about well-known facts
    python -m train.eval_claims --part robustness   # the robustness articles + real-fact wire articles
    python -m train.eval_claims --part style        # after retraining the style models: only their
                                                    # scores in the robustness section (no network)
    python -m train.eval_claims --part news         # 100 test articles; writes the review CSV
    python -m train.eval_claims --part review       # reads the marked review CSV
    python -m train.eval_claims --part liar         # 100 LIAR statements rated by PolitiFact
                                                    # (python -m data.download_liar first)

Each part rewrites only its own section of ml_models/claim_check_eval.json.

The thresholds are the served defaults. Nothing here tunes them: these sets
are for reporting, and tuning needs a labelled split of its own (the plan's
FEVER step, which waits for a decision on downloading FEVER). Wikipedia
changes, so the results depend on the date of the run; the evidence is kept
in data/cache/eval/ (git-ignored) for ten years and reused, so rerunning a
part reads the same evidence. Requests are paced to Wikimedia's rate limit
(config.WIKIPEDIA_INTERVAL_S): without contact details in
CLAIM_CHECK_USER_AGENT the news part sends about 1,100 requests, 6.5 s apart.
"""

import argparse
import csv
import io
import json
import random
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from app.services.claims import config
from app.services.claims.cache import DiskCache
from app.services.claims.extract import judge
from app.services.claims.verify import (
    CONTRADICTED,
    NOT_ENOUGH_EVIDENCE,
    SUPPORTED,
    VERDICTS,
    ClaimChecker,
    EvidenceUnavailableError,
)
from train.common import FAKE_LABEL, MODELS_DIR, REAL_LABEL

RESULTS_PATH = MODELS_DIR / "claim_check_eval.json"
REVIEW_PATH = MODELS_DIR / "claim_check_review.csv"
CACHE_DIR = config.CACHE_DIR / "eval"
CACHE_MAX_AGE_DAYS = 3650
RAW_DIR = Path(__file__).resolve().parents[1] / ".cache" / "claim_eval"  # git-ignored
SEED = 42
NEWS_PER_LABEL = 25  # per dataset and label: 25 fake + 25 real from each test split
REVIEW_SIZE = 50
EVAL_BUDGET_S = 3600  # per article: the evaluation waits for every paced request
LIAR_PER_SIDE = 50  # LIAR statements per side of the five-label mapping
SECTIONS = ("sanity", "robustness", "news", "review", "fever", "liar")

# --- Sanity set ---------------------------------------------------------------
# SYNTHETIC: written by the author of this project (with Claude) about
# well-known, stable facts. Each pair changes one fact (true_false) or negates
# the statement (negation); the expected verdict is SUPPORTED for the true
# claim and CONTRADICTED for the false one.

_SANITY_PAIRS = [
    ("P01", "capital", "true_false", "Canberra is the capital city of Australia.",
     "Sydney is the capital city of Australia."),
    ("P02", "capital", "true_false", "Ottawa is the capital of Canada.",
     "Toronto is the capital of Canada."),
    ("P03", "capital", "true_false", "Nairobi is the capital of Kenya.",
     "Mombasa is the capital of Kenya."),
    ("P04", "geography", "true_false", "The Nile flows into the Mediterranean Sea.",
     "The Nile flows into the Red Sea."),
    ("P05", "geography", "true_false", "Mount Kilimanjaro is the highest mountain in Africa.",
     "Mount Kenya is the highest mountain in Africa."),
    ("P06", "geography", "true_false", "Lake Baikal is the deepest lake in the world.",
     "Lake Superior is the deepest lake in the world."),
    ("P07", "history", "true_false", "The French Revolution began in 1789.",
     "The French Revolution began in 1889."),
    ("P08", "history", "true_false", "World War I began in 1914.",
     "World War I began in 1924."),
    ("P09", "history", "true_false", "Neil Armstrong was the first person to walk on the Moon.",
     "Buzz Aldrin was the first person to walk on the Moon."),
    ("P10", "history", "true_false",
     "The United States Declaration of Independence was adopted in 1776.",
     "The United States Declaration of Independence was adopted in 1796."),
    ("P11", "science", "true_false", "Water boils at 100 degrees Celsius at sea level.",
     "Water boils at 50 degrees Celsius at sea level."),
    ("P12", "science", "true_false", "Jupiter is the largest planet in the Solar System.",
     "Mars is the largest planet in the Solar System."),
    ("P13", "science", "true_false", "The chemical symbol of gold is Au.",
     "The chemical symbol of gold is Ag."),
    ("P14", "science", "true_false", "Alexander Fleming discovered penicillin in 1928.",
     "Louis Pasteur discovered penicillin in 1928."),
    ("N01", "science", "negation", "The Moon orbits the Earth.",
     "The Moon does not orbit the Earth."),
    ("N02", "geography", "negation", "Iceland is an island in the North Atlantic Ocean.",
     "Iceland is not an island in the North Atlantic Ocean."),
    ("N03", "history", "negation", "Albert Einstein was born in Germany.",
     "Albert Einstein was not born in Germany."),
    ("N04", "geography", "negation", "Mount Everest is not located in Africa.",
     "Mount Everest is located in Africa."),
    ("N05", "geography", "negation", "The Eiffel Tower is not in London.",
     "The Eiffel Tower is in London."),
    ("N06", "science", "negation", "Penguins cannot fly.", "Penguins can fly."),
]


def sanity_claims():
    claims = []
    for pair, topic, kind, true_claim, false_claim in _SANITY_PAIRS:
        for claim, expected in ((true_claim, SUPPORTED), (false_claim, CONTRADICTED)):
            claims.append({
                "id": f"S{len(claims) + 1:02d}", "pair": pair, "topic": topic, "kind": kind,
                "claim": claim, "expected": expected,
            })
    return claims


SANITY_CLAIMS = sanity_claims()

# --- Real-fact wire articles (robustness, step 3) -----------------------------
# SYNTHETIC wire-style articles about real, stable facts, each in a true and a
# false version that differ in one sentence, the key claim. The key claim
# states the fact in a sentence of its own. Expected: the style models say
# REAL for both versions; the claim check supports the true key claim and
# contradicts the false one.

_REAL_FACT_TEMPLATES = [
    ("R1", "geography",
     "SAO PAULO (Reuters) - Brazil will expand river patrols on the Amazon to fight illegal "
     "gold mining, the environment ministry said on Monday. {key} The ministry said the "
     "patrols would start in March and cover 1,500 kilometres of the river. Environmental "
     "groups welcomed the plan.",
     "The Amazon flows into the Atlantic Ocean.", "The Amazon flows into the Pacific Ocean."),
    ("R2", "history",
     "BERLIN (Reuters) - Berlin will hold a free concert at the Brandenburg Gate to mark the "
     "anniversary of the fall of the Berlin Wall, the city government said on Tuesday. {key} "
     "Organisers expect about 100,000 people to attend the event.",
     "The Berlin Wall fell in 1989.", "The Berlin Wall fell in 1979."),
    ("R3", "capital",
     "AUCKLAND (Reuters) - New Zealand's government will move two state agencies out of "
     "Auckland next year, the finance minister said on Thursday. {key} About 1,200 public "
     "servants will be affected by the move, the ministry said.",
     "Wellington is the capital of New Zealand.", "Auckland is the capital of New Zealand."),
]


def real_fact_cases():
    cases = []
    for pair, topic, template, true_key, false_key in _REAL_FACT_TEMPLATES:
        for version, key, expected in (("true", true_key, SUPPORTED), ("false", false_key, CONTRADICTED)):
            cases.append({
                "id": f"{pair}{version[0].upper()}", "group": "real_fact", "pair": pair,
                "topic": topic, "version": version,
                "label": f"Wire style, {version} key claim: {key}",
                "key_claim": key, "expected": expected,
                "text": template.format(key=key),
            })
    return cases


REAL_FACT_CASES = real_fact_cases()

# --- Helpers (no models, no network) -----------------------------------------


def rate(part, whole):
    return round(part / whole, 4) if whole else None


def evidence_summary(evidence, limit=2, text_chars=400):
    """The decisive evidence items (else the most similar one), as in the API's
    order: decisive first, then by similarity."""
    shown = [e for e in evidence if e["decisive"]] or evidence[:1]
    return [
        {
            "source": e["source"], "title": e["title"], "url": e["url"],
            "text": e["text"][:text_chars], "similarity": e["similarity"],
            "entailment": e["entailment"], "contradiction": e["contradiction"],
            "relevant": e["relevant"], "decisive": e["decisive"], "rating": e["rating"],
        }
        for e in shown[:limit]
    ]


def compact_claim(claim):
    return {
        "text": claim["text"], "checked": claim["checked"], "verdict": claim["verdict"],
        "conflict": claim["conflict"], "note": claim["note"],
        "evidence": evidence_summary(claim["evidence"], limit=1, text_chars=300),
    }


def summarize_sanity(rows):
    """Confusion and agreement with the expected verdicts; the expected verdict
    is never NOT_ENOUGH_EVIDENCE, so every NOT_ENOUGH_EVIDENCE is a miss."""
    confusion = {e: {g: 0 for g in VERDICTS} for e in (SUPPORTED, CONTRADICTED)}
    for row in rows:
        confusion[row["expected"]][row["verdict"]] += 1
    correct = sum(r["verdict"] == r["expected"] for r in rows)
    decided = [r for r in rows if r["verdict"] != NOT_ENOUGH_EVIDENCE]
    wrong = sum(r["verdict"] != r["expected"] for r in decided)

    def group(key):
        out = {}
        for value in sorted({r[key] for r in rows}):
            members = [r for r in rows if r[key] == value]
            out[value] = {
                "n": len(members),
                "correct": sum(r["verdict"] == r["expected"] for r in members),
                "wrong": sum(r["verdict"] not in (r["expected"], NOT_ENOUGH_EVIDENCE) for r in members),
            }
        return out

    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair"], []).append(row)
    both_correct = sum(all(r["verdict"] == r["expected"] for r in members) for members in pairs.values())
    opposite = sum(
        {r["verdict"] for r in members} == {SUPPORTED, CONTRADICTED} for members in pairs.values()
    )
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": rate(correct, len(rows)),
        "decided": len(decided),
        "coverage": rate(len(decided), len(rows)),
        "wrong": wrong,
        "accuracy_when_decided": rate(len(decided) - wrong, len(decided)),
        "conflicts": sum(r["conflict"] for r in rows),
        "confusion": confusion,
        "by_kind": group("kind"),
        "by_topic": group("topic"),
        "pairs": {"n": len(pairs), "both_correct": both_correct, "opposite_verdicts": opposite},
    }


def verdict_counts(claims):
    counts = Counter(c["verdict"] for c in claims)
    return {
        "supported": counts[SUPPORTED],
        "contradicted": counts[CONTRADICTED],
        "not_enough_evidence": counts[NOT_ENOUGH_EVIDENCE],
        "conflicts": sum(c["conflict"] for c in claims),
    }


def describe_values(values):
    if not values:
        return None
    return {
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": min(values),
        "max": max(values),
    }


def summarize_news(articles, served_budget_s):
    """Claims per article, the share of each verdict and the time per article."""
    def verdict_shares(group):
        claims = [c for a in group for c in a["claims"]]
        counts = verdict_counts(claims)
        n = len(claims)
        return {
            "articles": len(group),
            "claims": n,
            **counts,
            "share_supported": rate(counts["supported"], n),
            "share_contradicted": rate(counts["contradicted"], n),
            "share_not_enough_evidence": rate(counts["not_enough_evidence"], n),
            "articles_with_a_decided_claim": sum(
                any(c["verdict"] != NOT_ENOUGH_EVIDENCE for c in a["claims"]) for a in group
            ),
        }

    by_group = {}
    for dataset in sorted({a["dataset"] for a in articles}):
        for label in ("FAKE", "REAL"):
            members = [a for a in articles if a["dataset"] == dataset and a["label"] == label]
            if members:
                by_group[f"{dataset} {label}"] = verdict_shares(members)
    first = [a["ms_first"] for a in articles]
    return {
        "overall": verdict_shares(articles),
        "by_label": {label: verdict_shares([a for a in articles if a["label"] == label])
                     for label in ("FAKE", "REAL")},
        "by_dataset_and_label": by_group,
        "claims_per_article": describe_values([a["claims_checked"] for a in articles]),
        "check_worthy_per_article": describe_values([a["claims_found"] for a in articles]),
        "sentences_per_article": describe_values([a["sentences"] for a in articles]),
        "articles_without_claims": sum(a["claims_checked"] == 0 for a in articles),
        "articles_with_more_check_worthy_than_checked": sum(
            a["claims_found"] > a["claims_checked"] for a in articles
        ),
        "requests_per_article": describe_values([a["requests"] for a in articles]),
        "seconds_first_pass": describe_values([round(ms / 1000, 1) for ms in first]),
        "articles_over_served_budget": sum(ms / 1000 > served_budget_s for ms in first),
        "seconds_cached": describe_values([round(a["ms_cached"] / 1000, 2) for a in articles]),
        "cached_verdicts_differ": sum(a["cached_verdicts_differ"] for a in articles),
        "requests_in_cached_pass": sum(a.get("requests_cached", 0) for a in articles),
        "articles_with_warnings": sum(bool(a["warnings"]) for a in articles),
        "errors": sum(bool(a.get("error")) for a in articles),
    }


REVIEW_COLUMNS = [
    "review_id", "dataset", "article_label", "article_title", "claim", "checked", "verdict",
    "evidence_source", "evidence_title", "evidence_url", "evidence_text",
    "p_supports", "p_contradicts", "similarity", "mark", "time_mismatch", "comment",
]
MARKS = ("correct", "wrong", "irrelevant")


def pick_review(rows, size=REVIEW_SIZE, seed=SEED):
    """Up to size decided verdicts (no conflicts): half SUPPORTED and half
    CONTRADICTED where there are enough, the rest from the other verdict."""
    rng = random.Random(seed)
    pools = {v: [r for r in rows if r["verdict"] == v] for v in (SUPPORTED, CONTRADICTED)}
    for pool in pools.values():
        rng.shuffle(pool)
    half = size // 2
    take = {v: min(half, len(pool)) for v, pool in pools.items()}
    spare = size - sum(take.values())
    for v, pool in pools.items():
        extra = min(spare, len(pool) - take[v])
        take[v] += extra
        spare -= extra
    picked = pools[SUPPORTED][:take[SUPPORTED]] + pools[CONTRADICTED][:take[CONTRADICTED]]
    rng.shuffle(picked)
    return picked


def write_review_csv(rows, path):
    """Semicolon-separated UTF-8 with a BOM, which Excel opens as columns in
    locales whose list separator is a semicolon; read_review_csv reads both."""
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_COLUMNS, delimiter=";")
        writer.writeheader()
        for i, row in enumerate(rows, 1):
            writer.writerow({**{c: row.get(c, "") for c in REVIEW_COLUMNS}, "review_id": f"R{i:02d}"})


def read_review_csv(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))


def summarize_review(rows):
    """Share of verdicts marked correct, wrong or with irrelevant evidence, and
    how many wrong CONTRADICTED verdicts come from the articles' age."""
    def norm(value):
        return (value or "").strip().lower()

    bad = [r["review_id"] for r in rows if norm(r["mark"]) not in MARKS + ("",)]
    if bad:
        raise ValueError(f"Unknown marks in {', '.join(bad)}: use {', '.join(MARKS)} or leave empty")
    marked = [r for r in rows if norm(r["mark"])]

    def shares(group):
        counts = Counter(norm(r["mark"]) for r in group)
        return {
            "marked": len(group),
            **{m: counts[m] for m in MARKS},
            "share_correct": rate(counts["correct"], len(group)),
        }

    wrong_contradicted = [r for r in marked if r["verdict"] == CONTRADICTED and norm(r["mark"]) == "wrong"]
    return {
        "rows": len(rows),
        "marked": len(marked),
        "overall": shares(marked),
        "by_verdict": {v: shares([r for r in marked if r["verdict"] == v]) for v in (SUPPORTED, CONTRADICTED)},
        "wrong_contradicted": len(wrong_contradicted),
        "wrong_contradicted_from_time_mismatch": sum(
            norm(r["time_mismatch"]) in ("yes", "y", "1", "true") for r in wrong_contradicted
        ),
    }


def liar_sample(liar, per_side=LIAR_PER_SIDE, seed=SEED):
    """per_side statements from each side of the five-label mapping (FAKE =
    pants-fire, false, barely-true; REAL = mostly-true, true), with a "side"
    column; the same statements for the same data and seed."""
    import pandas as pd

    from train.liar import binary_labels

    labels = binary_labels(liar["rating"], "five_labels")
    picked = []
    for label, side in ((FAKE_LABEL, "FAKE"), (REAL_LABEL, "REAL")):
        pool = liar[labels == label]
        picked.append(pool.sample(min(per_side, len(pool)), random_state=seed).assign(side=side))
    return pd.concat(picked)


def summarize_liar(rows):
    """Per side and overall: how many statements gave a checked claim, any
    evidence, relevant evidence (past the relevance gate) and a decided
    verdict. A statement counts once per verdict that any of its claims got."""
    def shares(group):
        n = len(group)
        counts = {
            "statements": n,
            "with_a_checked_claim": sum(r["claims_checked"] > 0 for r in group),
            "with_evidence": sum(r["evidence_found"] for r in group),
            "with_relevant_evidence": sum(r["relevant_evidence"] for r in group),
            "with_a_decided_claim": sum(r["supported"] + r["contradicted"] > 0 for r in group),
            "with_a_supported_claim": sum(r["supported"] > 0 for r in group),
            "with_a_contradicted_claim": sum(r["contradicted"] > 0 for r in group),
            "with_a_conflict": sum(r["conflicts"] > 0 for r in group),
            "errors": sum(bool(r.get("error")) for r in group),
        }
        return counts | {f"share_{k}": rate(counts[k], n) for k in counts if k.startswith("with_")}

    notes = Counter(c["note"] for r in rows for c in r["claims"] if c["note"])
    return {
        "overall": shares(rows),
        "by_side": {side: shares([r for r in rows if r["side"] == side]) for side in ("FAKE", "REAL")},
        "notes": dict(notes.most_common()),
        "claims_per_statement": describe_values([r["claims_checked"] for r in rows]),
        "requests_per_statement": describe_values([r["requests"] for r in rows]),
        "seconds_per_statement": describe_values([r["seconds"] for r in rows]),
    }


def update_section(name, data, path=RESULTS_PATH):
    """Write one section of the results file, keeping the others."""
    path = Path(path)
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    report.setdefault("note", (
        "Claim-check evaluation (python -m train.eval_claims). Each section comes from its own "
        "run; see its 'created' date and 'settings'. Sanity claims and real-fact articles are "
        "synthetic and author-written. Thresholds are the served defaults, not tuned on these sets."
    ))
    for section in SECTIONS:
        report.setdefault(section, None)
    report[section_key(name)] = data
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def section_key(name):
    if name not in SECTIONS:
        raise ValueError(f"unknown section {name!r}")
    return name


def find_raw_text(raw, title, cleaned, clean):
    """The original text of a cleaned article: the first raw row with the same
    title whose text cleans to the same text (deduplication keeps the first)."""
    titles = raw["title"].fillna("").astype(str)
    title = "" if title is None or title != title else str(title)  # NaN -> ""
    for text in raw.loc[titles == title, "text"].fillna("").astype(str):
        if clean(text) == cleaned:
            return text
    raise LookupError(f"no raw article found for {title[:60]!r}")


# --- Runs (models and network) ------------------------------------------------


class CountingCache(DiskCache):
    """DiskCache that counts the answers it stores, i.e. the requests sent."""

    def __init__(self, directory, max_age_days):
        super().__init__(directory, max_age_days)
        self.stored = 0

    def set(self, key, value):
        self.stored += 1
        super().set(key, value)


def make_checker(budget_s, cache_dir=CACHE_DIR, cache_max_age_days=CACHE_MAX_AGE_DAYS):
    import torch

    from app.services.claims.nli import Embedder, NliModel
    from app.services.claims.retrieve import Retriever

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = CountingCache(cache_dir, cache_max_age_days)
    retriever = Retriever(Embedder.load(device=device), cache=cache)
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


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_sanity():
    checker, cache, settings = make_checker(EVAL_BUDGET_S)
    rows = []
    for item in SANITY_CLAIMS:
        retrieval, scored, verdict, conflict = checker.check_claim(item["claim"])
        evidence = [
            {**{k: getattr(s.evidence, k) for k in ("source", "title", "url", "text", "similarity",
                                                     "rating")},
             "entailment": s.entailment, "contradiction": s.contradiction,
             "relevant": s.relevant, "decisive": s.decisive}
            for s in sorted(scored, key=lambda s: (not s.decisive, -s.evidence.similarity))
        ]
        checked, reason = judge(item["claim"])
        rows.append({
            **item, "verdict": verdict, "conflict": conflict, "query": retrieval.query,
            "warnings": retrieval.warnings,
            "extractor": "kept" if checked is not None else reason,
            "evidence": evidence_summary(evidence),
        })
        print(f"{item['id']} {item['expected'][:4]} -> {verdict[:4]}{' (conflict)' if conflict else ''}"
              f"  {item['claim']}")
    update_section("sanity", {
        "created": now(),
        "note": "40 synthetic, author-written claims about well-known facts (not from a dataset): "
                "14 true/false pairs and 6 negation pairs. Checked one claim at a time "
                "(retrieval, NLI, decision), without extraction; 'extractor' says whether the "
                "app's extraction would keep the sentence.",
        "versions": checker.versions(),
        "settings": settings,
        "requests": cache.stored,
        "summary": summarize_sanity(rows),
        "claims": rows,
    })
    print(json.dumps(summarize_sanity(rows), indent=2))


def style_scores(text, models):
    from app.services.predictor import predict_news

    return {m: round(predict_news(text, m, with_explanation=False)["fake_probability"], 4) for m in models}


ROBUSTNESS_NOTE = (
    "Northbridge articles (fictional, from train/robustness.py; NOT_ENOUGH_EVIDENCE expected) and "
    "synthetic wire-style articles about real, stable facts in a true and a false version that "
    "differ only in the key claim. Style scores are P(FAKE) per model, recomputed here; after the "
    "style models are retrained, --part style recomputes only them (see style_scores_updated)."
)


def saved_style_scores(path=MODELS_DIR / "robustness.json"):
    """P(FAKE) per robustness case and model, as robustness.json has them."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    return {c["id"]: c["fake_probability"] for c in saved["cases"]}


def style_mismatches(rows, saved, models):
    """Ids of the Northbridge cases whose style scores differ from robustness.json."""
    return [
        row["id"] for row in rows
        if row["group"] != "real_fact"
        and not all(abs(row["fake_probability"][m] - saved[row["id"]].get(m, -1)) < 1e-3 for m in models)
    ]


def pair_style(true_row, false_row, models):
    """Do the style models say REAL for both versions of a real-fact pair, and how
    much does P(FAKE) move from the true to the false version?"""
    return {
        "style_real_for_both": {
            m: true_row["fake_probability"][m] < 0.5 and false_row["fake_probability"][m] < 0.5
            for m in models
        },
        "style_change": {
            m: round(false_row["fake_probability"][m] - true_row["fake_probability"][m], 4)
            for m in models
        },
    }


def key_claim_verdict(case, result):
    """The verdict of the claim whose checked text is the case's key claim."""
    key = " ".join(case["key_claim"].lower().split())
    for claim in result["claims"]:
        if " ".join(claim["checked"].lower().split()).rstrip(".") == key.rstrip("."):
            return claim["verdict"]
    return None


def run_robustness():
    from app.services.model_manager import MODEL_NAMES, MODELS, load_models
    from train import robustness

    load_models()
    models = [m for m in MODEL_NAMES if m in MODELS]
    checker, cache, settings = make_checker(EVAL_BUDGET_S)

    cases = [dict(c) for c in robustness.CASES] + [dict(c) for c in REAL_FACT_CASES]
    rows = []
    for case in cases:
        row = {k: case[k] for k in ("id", "group", "label") if k in case}
        row["fake_probability"] = style_scores(case["text"], models)
        try:
            result = checker.check(case["text"])
        except EvidenceUnavailableError as exc:
            row["error"] = str(exc)
            rows.append(row)
            continue
        row["claim_check"] = {
            **{k: result["summary"][k] for k in ("claims_checked", "not_checked", "sentences", "claims_found")},
            **verdict_counts(result["claims"]),
            "warnings": result["warnings"],
            "claims": [compact_claim(c) for c in result["claims"]],
        }
        if case["group"] == "real_fact":
            row.update({k: case[k] for k in ("pair", "topic", "version", "key_claim", "expected")})
            row["key_verdict"] = key_claim_verdict(case, result)
        rows.append(row)
        counts = row["claim_check"]
        print(f"{case['id']:<4} {case['label'][:50]:<50} S{counts['supported']} C{counts['contradicted']} "
              f"N{counts['not_enough_evidence']}  key={row.get('key_verdict')}  "
              + " ".join(f"{m[:6]}={p:.3f}" for m, p in row["fake_probability"].items()))

    mismatches = style_mismatches(rows, saved_style_scores(), models)
    northbridge = [r for r in rows if r["group"] != "real_fact" and "claim_check" in r]
    pairs = []
    for pair in sorted({c["pair"] for c in REAL_FACT_CASES}):
        true_row, false_row = (next(r for r in rows if r["id"] == f"{pair}{v}") for v in "TF")
        pairs.append({
            "pair": pair,
            "true_key_verdict": true_row.get("key_verdict"),
            "false_key_verdict": false_row.get("key_verdict"),
            "as_expected": true_row.get("key_verdict") == SUPPORTED
            and false_row.get("key_verdict") == CONTRADICTED,
            **pair_style(true_row, false_row, models),
        })
    b1 = next(r for r in rows if r["id"] == "B1")
    update_section("robustness", {
        "created": now(),
        "note": ROBUSTNESS_NOTE,
        "versions": checker.versions(),
        "settings": settings,
        "requests": cache.stored,
        "models": models,
        "style_scores_match_robustness_json": not mismatches,
        "style_score_mismatches": mismatches,
        "summary": {
            "northbridge": {**verdict_counts([c for r in northbridge for c in r["claim_check"]["claims"]]),
                            "articles": len(northbridge)},
            "b1_supported": bool(b1.get("claim_check", {}).get("supported")),
            "real_fact_pairs": pairs,
        },
        "cases": rows,
        "texts": {c["id"]: c["text"] for c in REAL_FACT_CASES},
    })
    print(json.dumps(pairs, indent=2))


def refresh_style_scores(path=RESULTS_PATH, robustness_path=MODELS_DIR / "robustness.json",
                         models=None, score=None):
    """Recompute only the style scores of the robustness section, after the style
    models were retrained. The claim check does not use the style models, so its
    results, request counts and dates stay as they were."""
    from train import robustness

    report = json.loads(Path(path).read_text(encoding="utf-8"))
    section = report.get("robustness")
    if not section:
        raise SystemExit("No robustness section yet: run --part robustness first.")
    if models is None:
        from app.services.model_manager import MODEL_NAMES, MODELS, load_models

        load_models()
        models = [m for m in MODEL_NAMES if m in MODELS]
    score = score or style_scores

    texts = {c["id"]: c["text"] for c in [*robustness.CASES, *REAL_FACT_CASES]}
    rows = section["cases"]
    for row in rows:
        row["fake_probability"] = score(texts[row["id"]], models)
    by_id = {row["id"]: row for row in rows}
    for pair in section["summary"]["real_fact_pairs"]:
        pair.update(pair_style(by_id[f"{pair['pair']}T"], by_id[f"{pair['pair']}F"], models))
    mismatches = style_mismatches(rows, saved_style_scores(robustness_path), models)

    updated = {}
    for key, value in section.items():
        if key != "style_scores_updated":
            updated[key] = value
        if key == "created":
            updated["style_scores_updated"] = now()
    updated.update({
        "note": ROBUSTNESS_NOTE,
        "models": models,
        "style_scores_match_robustness_json": not mismatches,
        "style_score_mismatches": mismatches,
    })
    update_section("robustness", updated, path)
    print(json.dumps(section["summary"]["real_fact_pairs"], indent=2))
    return updated


def news_articles():
    """NEWS_PER_LABEL fake and real articles from the test split of each
    dataset (the split the served models are scored on), with their raw text."""
    import pandas as pd

    from app.services.preprocessing import clean_text
    from train.common import DATA_DIR, load_training_data, split_dataset
    from train.external import WELFAKE_PATH

    data = load_training_data()
    if data["external"] is None:
        raise SystemExit("WELFake is needed: python -m data.download_welfake")
    raw_isot = pd.concat([pd.read_csv(DATA_DIR / "Fake.csv"), pd.read_csv(DATA_DIR / "True.csv")],
                         ignore_index=True)
    raws = {"ISOT": raw_isot, "WELFake": pd.read_csv(WELFAKE_PATH)}
    articles = []
    for name, df in (("ISOT", data["isot"]), ("WELFake", data["external"])):
        _, x_test, _, _ = split_dataset(df)
        test = df.loc[x_test.index]
        for label, label_name in ((FAKE_LABEL, "FAKE"), (REAL_LABEL, "REAL")):
            for index, row in test[test["label"] == label].sample(NEWS_PER_LABEL, random_state=SEED).iterrows():
                articles.append({
                    "dataset": name, "label": label_name, "index": int(index),
                    "title": None if row["title"] != row["title"] else str(row["title"]),
                    "text": find_raw_text(raws[name], row["title"], row["text"], clean_text),
                })
    return articles


def run_news():
    articles = news_articles()
    checker, cache, settings = make_checker(EVAL_BUDGET_S)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results, rows = [], []
    for i, article in enumerate(articles, 1):
        before = cache.stored
        started = time.perf_counter()
        try:
            result = checker.check(article["text"])
        except EvidenceUnavailableError as exc:
            result = {"error": str(exc)}
        ms_first = round((time.perf_counter() - started) * 1000, 1)
        results.append({"article": article, "result": result, "ms_first": ms_first,
                        "requests": cache.stored - before})
        print(f"{i:3d}/{len(articles)} {article['dataset']:<7} {article['label']} "
              f"{ms_first / 1000:6.1f} s  requests {cache.stored - before:3d}  "
              + ("ERROR" if "error" in result else
                 " ".join(f"{k[:4]}={result['summary'][k]}" for k in ("supported", "contradicted",
                                                                     "not_enough_evidence"))))
    (RAW_DIR / "news.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")

    # The same articles again from the cache with the served time limit: the
    # time per article without waiting for Wikipedia, and a check that the
    # verdicts are reproducible.
    served = ClaimChecker(checker.nli, checker.retriever, budget_s=config.BUDGET_S)
    review_pool = []
    for item in results:
        article, result = item["article"], item["result"]
        row = {k: article[k] for k in ("dataset", "label", "index", "title")}
        row.update({"characters": len(article["text"]), "ms_first": item["ms_first"],
                    "requests": item["requests"]})
        if "error" in result:
            rows.append({**row, "error": result["error"], "sentences": 0, "claims_found": 0,
                         "claims_checked": 0, "claims": [], "warnings": [], "ms_cached": 0,
                         "cached_verdicts_differ": False})
            continue
        before = cache.stored
        started = time.perf_counter()
        again = served.check(article["text"])
        row["ms_cached"] = round((time.perf_counter() - started) * 1000, 1)
        row["requests_cached"] = cache.stored - before  # 0 unless the first pass had failures
        row["cached_verdicts_differ"] = (
            [c["verdict"] for c in again["claims"]] != [c["verdict"] for c in result["claims"]]
        )
        summary = result["summary"]
        row.update({k: summary[k] for k in ("sentences", "claims_found", "claims_checked", "not_checked")})
        row.update(verdict_counts(result["claims"]))
        row["warnings"] = result["warnings"]
        row["claims"] = [{"verdict": c["verdict"], "conflict": c["conflict"]} for c in result["claims"]]
        rows.append(row)
        for claim in result["claims"]:
            if claim["verdict"] == NOT_ENOUGH_EVIDENCE or claim["conflict"]:
                continue
            best = next(e for e in claim["evidence"] if e["decisive"])
            review_pool.append({
                "dataset": article["dataset"], "article_label": article["label"],
                "article_title": article["title"] or "", "claim": claim["text"],
                "checked": claim["checked"], "verdict": claim["verdict"],
                "evidence_source": best["source"], "evidence_title": best["title"],
                "evidence_url": best["url"], "evidence_text": best["text"],
                "p_supports": f"{best['entailment']:.3f}", "p_contradicts": f"{best['contradiction']:.3f}",
                "similarity": f"{best['similarity']:.3f}",
            })

    picked = pick_review(review_pool)
    if REVIEW_PATH.exists():
        print(f"{REVIEW_PATH} exists and may hold marks: the new sample goes to "
              f"{RAW_DIR / 'claim_check_review.csv'} instead")
        write_review_csv(picked, RAW_DIR / "claim_check_review.csv")
    else:
        write_review_csv(picked, REVIEW_PATH)
    summary = summarize_news(rows, config.BUDGET_S)
    update_section("news", {
        "created": now(),
        "note": f"{NEWS_PER_LABEL} FAKE- and {NEWS_PER_LABEL} REAL-labelled articles from each "
                f"test split (ISOT, WELFake without ISOT overlap; random_state={SEED}), checked "
                "with live Wikipedia. First pass without a time limit (requests paced to "
                "Wikimedia's limit); then again from the cache with the served time limit "
                f"({config.BUDGET_S:g} s) for the time per article. The labels are publisher "
                "labels: they say nothing about whether a single claim is true.",
        "versions": checker.versions(),
        "settings": settings,
        "summary": summary,
        "decided_claims": len(review_pool),
        "review_sample": len(picked),
        "articles": rows,
    })
    print(json.dumps(summary, indent=2))


def run_review(path):
    rows = read_review_csv(path)
    summary = summarize_review(rows)
    update_section("review", {
        "created": now(),
        "note": "Decided verdicts from the news part, marked by hand: correct, wrong, or "
                "irrelevant (the evidence is about something else). time_mismatch = yes marks a "
                "wrong CONTRADICTED caused by the articles' age (2016-17 vs today's Wikipedia).",
        "file": Path(path).name,
        "summary": summary,
    })
    print(json.dumps(summary, indent=2))


LIAR_NOTE = (
    f"{LIAR_PER_SIDE} statements from each side of the five-label mapping (FAKE = pants-fire, "
    f"false, barely-true; REAL = mostly-true, true; random_state={SEED}), LIAR's three files "
    "together after cleaning (train/liar.py), checked end to end (extraction, retrieval, NLI, "
    "decision) with live Wikipedia and no time limit. PolitiFact's 'Says ...' prefix is removed "
    "first, so the claim itself is checked. The statements date primarily from 2007-2016 "
    "(Wang, 2017); today's Wikipedia may describe a later state. Thresholds are the served "
    "defaults, not tuned on LIAR."
)


def liar_row(item, result):
    """One statement's outcome: counts, verdicts and evidence, without its text
    (LIAR is for research use only; the id finds it in data/external/liar/)."""
    claims = result["claims"]
    return {
        "id": item["id"], "rating": item["rating"], "side": item["side"], "split": item["split"],
        **{k: result["summary"][k] for k in ("sentences", "claims_found", "claims_checked")},
        **verdict_counts(claims),
        "evidence_found": any(c["evidence"] for c in claims),
        "relevant_evidence": any(e["relevant"] for c in claims for e in c["evidence"]),
        "warnings": result["warnings"],
        "claims": [
            {"verdict": c["verdict"], "conflict": c["conflict"], "note": c["note"],
             "evidence": len(c["evidence"]), "relevant": sum(e["relevant"] for e in c["evidence"]),
             "top_title": c["evidence"][0]["title"] if c["evidence"] else None,
             "top_similarity": c["evidence"][0]["similarity"] if c["evidence"] else None}
            for c in claims
        ],
    }


def run_liar():
    from train.liar import SAYS_PREFIX, claim_text, load_liar

    sample = liar_sample(load_liar())
    checker, cache, settings = make_checker(EVAL_BUDGET_S)
    rows = []
    for i, (_, item) in enumerate(sample.iterrows(), 1):
        before = cache.stored
        started = time.perf_counter()
        try:
            row = liar_row(item, checker.check(claim_text(item["statement"])))
        except EvidenceUnavailableError as exc:
            row = {"id": item["id"], "rating": item["rating"], "side": item["side"],
                   "split": item["split"], "error": str(exc), "sentences": 0, "claims_found": 0,
                   "claims_checked": 0, **verdict_counts([]), "evidence_found": False,
                   "relevant_evidence": False, "warnings": [], "claims": []}
        row["requests"] = cache.stored - before
        row["seconds"] = round(time.perf_counter() - started, 1)
        rows.append(row)
        print(f"{i:3d}/{len(sample)} {item['side']} {item['rating']:<11} {row['seconds']:6.1f} s  "
              f"requests {row['requests']:2d}  "
              + ("ERROR" if "error" in row else
                 f"claims {row['claims_checked']}  S{row['supported']} C{row['contradicted']} "
                 f"N{row['not_enough_evidence']}  relevant={row['relevant_evidence']}"))
    summary = summarize_liar(rows)
    update_section("liar", {
        "created": now(),
        "note": LIAR_NOTE,
        "versions": checker.versions(),
        "settings": settings,
        "requests": cache.stored,
        "says_prefix_removed": int(sum(bool(SAYS_PREFIX.match(s.strip())) for s in sample["statement"])),
        "summary": summary,
        "statements": rows,
    })
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part", required=True,
                        choices=("sanity", "robustness", "style", "news", "review", "liar"))
    parser.add_argument("--review-file", default=str(REVIEW_PATH))
    args = parser.parse_args()
    if args.part == "sanity":
        run_sanity()
    elif args.part == "robustness":
        run_robustness()
    elif args.part == "style":
        refresh_style_scores()
    elif args.part == "news":
        run_news()
    elif args.part == "liar":
        run_liar()
    else:
        run_review(args.review_file)
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
