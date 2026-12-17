"""Prepare the defence demo (docs/DEMO.md).

Runs the demo articles through every loaded style model and the claim check and
writes ml_models/demo.json: the expected output of both signals. The claim check
uses the served settings and the API's own evidence cache (data/cache/), so
afterwards the API gives the same verdicts for these articles without internet,
as long as the cached entries count as fresh (CLAIM_CACHE_MAX_AGE_DAYS; see
docs/DEMO.md). Run from backend/; needs requirements-dl.txt and
python -m data.download_claim_models, and internet access the first time:

    python -m train.demo        # a few minutes the first time (Wikipedia, paced), seconds later

The articles are SYNTHETIC, written for this project (with Claude): their claims
are about well-known, stable facts, or about the fictional town of Northbridge
(train/robustness.py). Nothing here is a real news report.
"""

import json
import time
from datetime import UTC, datetime

from app.services.claims import config
from train import robustness
from train.common import MODELS_DIR
from train.eval_claims import (
    REAL_FACT_CASES,
    compact_claim,
    key_claim_verdict,
    make_checker,
    style_scores,
    verdict_counts,
)

RESULTS_PATH = MODELS_DIR / "demo.json"
# The first run waits for every paced request; the API stops an article after
# config.BUDGET_S (90 s), which these short articles never reach from the cache.
BUDGET_S = 3600

_ROBUSTNESS = {c["id"]: c for c in robustness.CASES}
_REAL_FACT = {c["id"]: c for c in REAL_FACT_CASES}

_ICELAND = (
    "Iceland will open a new ferry route to the Faroe Islands next summer, the transport "
    "ministry said on Wednesday. {key} The route will run twice a week from May to "
    "September, the ministry said."
)

DEMO_CASES = [
    {
        "id": "D1", "label": "Wire style, true claim (real-fact case R1T)",
        "text": _REAL_FACT["R1T"]["text"], "key_claim": _REAL_FACT["R1T"]["key_claim"],
        "shows": "A news-agency report with a true key claim: the style models say REAL and "
                 "the claim check can support the key claim.",
    },
    {
        "id": "D2", "label": "Wire style, false claim (real-fact case R1F)",
        "text": _REAL_FACT["R1F"]["text"], "key_claim": _REAL_FACT["R1F"]["key_claim"],
        "shows": "The same report with one false sentence: the style models still say REAL, "
                 "the claim check can contradict the key claim. The two signals disagree.",
    },
    {
        "id": "D3", "label": "Tabloid style, false claim",
        "text": (
            "WOW. You won't believe what they are hiding from you!!! The Great Wall of China "
            "is visible from the Moon with the naked eye. The so-called experts will never "
            "admit it. Share this before it gets deleted!"
        ),
        "key_claim": "The Great Wall of China is visible from the Moon with the naked eye.",
        "shows": "A false claim in tabloid style: both signals object, for different reasons "
                 "(the style, and the evidence).",
    },
    {
        "id": "D4", "label": "Wire style, absurd claim (robustness case B1)",
        "text": _ROBUSTNESS["B1"]["text"], "key_claim": None,
        "shows": "An absurd claim about a fictional town in news-agency style: the style "
                 "models say REAL, and the claim check finds nothing to decide with "
                 "(NOT ENOUGH EVIDENCE), which is not the same as true.",
    },
    {
        "id": "D5", "label": "Wire style, famous debunked claim",
        "text": (
            "Health officials will start a new campaign to raise vaccination rates among "
            "young children, the health ministry said on Monday. The MMR vaccine causes "
            "autism in young children. The campaign will run in schools and clinics from "
            "September, the ministry said."
        ),
        "key_claim": "The MMR vaccine causes autism in young children.",
        "shows": "A well-known, debunked health claim inside a neutral report: the style "
                 "models judge the wording, the claim check the claim.",
    },
    {
        "id": "D6", "label": "Negation pair, true version",
        "text": _ICELAND.format(key="Iceland is an island in the North Atlantic Ocean."),
        "key_claim": "Iceland is an island in the North Atlantic Ocean.",
        "shows": "With D7: one added \"not\" barely moves the style scores, while the claim "
                 "check can turn SUPPORTED into CONTRADICTED.",
    },
    {
        "id": "D7", "label": "Negation pair, negated version",
        "text": _ICELAND.format(key="Iceland is not an island in the North Atlantic Ocean."),
        "key_claim": "Iceland is not an island in the North Atlantic Ocean.",
        "shows": "The negated version of D6.",
    },
]

NOTE = (
    "Demo articles for the defence (docs/DEMO.md): SYNTHETIC, written for this project, not "
    "real news. Style scores are P(FAKE) per loaded model (verdict FAKE from 0.5). The claim "
    "check uses the served settings and the API's evidence cache (data/cache/), so the API "
    "gives these verdicts offline while the cached entries count as fresh; Wikipedia changes, "
    "so a run with fresh evidence can differ."
)


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def run(path=RESULTS_PATH, checker=None, cache=None, settings=None, models=None, score=None):
    """Check every demo case with both signals and write the results file.

    checker/cache/settings and models/score can be replaced (the tests use
    fakes); by default the served style models and the claim check are loaded."""
    if models is None:
        from app.services.model_manager import MODEL_NAMES, MODELS, load_models

        load_models()
        models = [m for m in MODEL_NAMES if m in MODELS]
    if checker is None:
        checker, cache, settings = make_checker(BUDGET_S, config.CACHE_DIR, config.CACHE_MAX_AGE_DAYS)
    score = score or style_scores

    rows = []
    for case in DEMO_CASES:
        probabilities = score(case["text"], models)
        started = time.perf_counter()
        result = checker.check(case["text"])
        seconds = round(time.perf_counter() - started, 1)
        row = {
            **{k: case[k] for k in ("id", "label", "shows", "key_claim")},
            "style": {
                m: {"fake_probability": p, "verdict": "FAKE" if p >= 0.5 else "REAL"}
                for m, p in probabilities.items()
            },
            "key_verdict": key_claim_verdict(case, result) if case["key_claim"] else None,
            "claim_check": {
                **{k: result["summary"][k] for k in ("claims_checked", "not_checked", "sentences",
                                                     "claims_found")},
                **verdict_counts(result["claims"]),
                "seconds": seconds,
                "warnings": result["warnings"],
                "claims": [compact_claim(c) for c in result["claims"]],
            },
            "text": case["text"],
        }
        rows.append(row)
        print(f"{case['id']} {case['label'][:48]:<48} key={row['key_verdict']}  "
              + " ".join(f"{m[:6]}={v['fake_probability']:.3f}" for m, v in row["style"].items()))

    report = {
        "created": now(),
        "note": NOTE,
        "versions": checker.versions(),
        "settings": settings,
        "requests": cache.stored if cache is not None else None,
        "models": models,
        "cases": rows,
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    report = run()
    print(f"Saved {RESULTS_PATH} ({report['requests']} requests sent)")


if __name__ == "__main__":
    main()
