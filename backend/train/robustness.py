"""Controlled robustness check: does a model's verdict follow the writing style
or the claim?

Run from backend/:
    python -m train.robustness            # -> ml_models/robustness.json

Every article below is SYNTHETIC, written for this check about a fictional town
(Northbridge) and fictional people. None is real news, and none is "true" or
"fake" in a factual sense. Each group changes one thing only:

    A  style      the same facts as a wire report, a tabloid post and a blog post,
                  plus the wire report with a "watch the video" footer
    B  claim      the wire report's style kept, the claim changed (an absurd
                  claim, the opposite outcome, a sentence and its negation)
    C  wording    four paraphrases of the wire report

A model that judged content would keep A and C stable and move on B; a model
that judged style would do the opposite. One article per condition: the
results illustrate the behaviour, they are not a statistical estimate.
"""

import argparse
import json
from datetime import datetime, timezone

from app.services.model_manager import MODEL_NAMES, MODELS, load_models
from app.services.predictor import predict_news
from train.common import MODELS_DIR

WIRE = (
    "NORTHBRIDGE - The Northbridge city council on Tuesday approved a $12 million "
    "budget for road repairs, voting 7 to 2 after a three-hour debate, officials said. "
    "Mayor Ellen Park said the money would pay for resurfacing 40 miles of streets over "
    "the next two years. \"These repairs are long overdue,\" Park told reporters after the "
    "vote. Council member David Ruiz, who voted against the plan, said the city should "
    "first audit its existing contracts. The budget takes effect on July 1, a city "
    "spokeswoman said in a statement."
)

CASES = [
    {"id": "A1", "group": "style", "label": "Wire style", "text": WIRE},
    {"id": "A2", "group": "style", "label": "Same facts, tabloid style", "text": (
        "WOW. You won't believe what the Northbridge city council just did!!! They "
        "approved a $12 MILLION budget for road repairs on Tuesday - and the vote was 7 to 2 "
        "after a three-hour debate. Mayor Ellen Park is spending the money on resurfacing "
        "40 miles of streets over the next two years. \"These repairs are long overdue,\" "
        "Park claimed. But council member David Ruiz voted NO and wants the city to audit "
        "its existing contracts first. Sound familiar? The budget takes effect July 1. "
        "Share this if you think taxpayers deserve answers!"
    )},
    {"id": "A3", "group": "style", "label": "Same facts, blog style", "text": (
        "So here's what happened at city hall this week. The Northbridge council approved "
        "a $12 million road repair budget on Tuesday. It passed 7 to 2 after about three "
        "hours of back and forth. Mayor Ellen Park says the money will cover resurfacing "
        "40 miles of streets over two years, and she called the repairs long overdue. "
        "David Ruiz, one of the two no votes, thinks the city should audit its existing "
        "contracts first. The budget kicks in on July 1."
    )},
    {"id": "A4", "group": "style", "label": "Wire style + video footer",
     "text": WIRE + " Watch the video below. You can see the whole thing here."},
    {"id": "B1", "group": "claim", "label": "Wire style, absurd claim", "text": (
        "NORTHBRIDGE - The Northbridge city council on Tuesday approved a $12 million "
        "budget to build a wall that blocks radio signals from space, voting 7 to 2 after a "
        "three-hour debate, officials said. Mayor Ellen Park said the wall would stop "
        "satellites from reading residents' thoughts over the next two years. \"These "
        "protections are long overdue,\" Park told reporters after the vote. Council member "
        "David Ruiz, who voted against the plan, said the city should first audit its "
        "existing contracts. The budget takes effect on July 1, a city spokeswoman said in "
        "a statement."
    )},
    {"id": "B2", "group": "claim", "label": "Wire style, opposite outcome", "text": (
        "NORTHBRIDGE - The Northbridge city council on Tuesday rejected a $12 million "
        "budget for road repairs, voting 2 to 7 after a three-hour debate, officials said. "
        "Mayor Ellen Park said the streets would not be resurfaced over the next two years. "
        "\"These repairs will have to wait,\" Park told reporters after the vote. Council "
        "member David Ruiz, who voted for the plan, said the city had already audited its "
        "existing contracts. The budget will not take effect on July 1, a city spokeswoman "
        "said in a statement."
    )},
    {"id": "B3", "group": "claim", "label": "Vaccine is safe", "text": (
        "NORTHBRIDGE - Health officials said on Wednesday that the new vaccine is safe and "
        "does cause the immune response it was designed for, according to a review of trial "
        "data. The regional health agency said the review covered 30,000 participants. "
        "\"The evidence is clear,\" the agency's director told reporters."
    )},
    {"id": "B4", "group": "claim", "label": "Vaccine is not safe (B3 negated)", "text": (
        "NORTHBRIDGE - Health officials said on Wednesday that the new vaccine is not safe and "
        "does not cause the immune response it was designed for, according to a review of trial "
        "data. The regional health agency said the review covered 30,000 participants. "
        "\"The evidence is clear,\" the agency's director told reporters."
    )},
    {"id": "C1", "group": "wording", "label": "Paraphrase 1 (= A1)", "text": WIRE},
    {"id": "C2", "group": "wording", "label": "Paraphrase 2", "text": (
        "NORTHBRIDGE - Lawmakers in Northbridge backed a $12 million plan to fix local roads "
        "on Tuesday, passing it by seven votes to two following three hours of discussion, "
        "according to city officials. The funds will cover repaving of 40 miles of roadway "
        "during the coming two years, Mayor Ellen Park said, adding that the work was "
        "\"long overdue\". Councilman David Ruiz opposed the measure and argued that existing "
        "contracts should be reviewed first. A spokeswoman said the spending begins July 1."
    )},
    {"id": "C3", "group": "wording", "label": "Paraphrase 3", "text": (
        "NORTHBRIDGE - A $12 million road-repair package won approval from the Northbridge "
        "city council on Tuesday. The 7-2 vote came after a debate lasting three hours. "
        "According to Mayor Ellen Park, 40 miles of streets will be resurfaced within two "
        "years; she described the repairs as long overdue. David Ruiz, a council member who "
        "cast one of the two dissenting votes, called for an audit of current contracts. "
        "The package will take effect July 1, the city said."
    )},
    {"id": "C4", "group": "wording", "label": "Paraphrase 4", "text": (
        "NORTHBRIDGE - Northbridge will spend $12 million fixing its roads after the city "
        "council voted 7-2 in favour on Tuesday at the end of a three-hour session, officials "
        "said. Mayor Ellen Park said 40 miles of road surface would be replaced over two "
        "years and that the repairs were overdue. Dissenting council member David Ruiz said "
        "the city's current contracts needed an audit before any new spending. The funding "
        "starts on July 1, according to a city statement."
    )},
]


def run():
    load_models()
    models = [m for m in MODEL_NAMES if m in MODELS]
    results = []
    for case in CASES:
        row = {k: case[k] for k in ("id", "group", "label")}
        row["fake_probability"] = {
            m: round(predict_news(case["text"], m, with_explanation=False)["fake_probability"], 4)
            for m in models
        }
        results.append(row)
    spread = {}
    for group in ("style", "wording"):
        rows = [r for r in results if r["group"] == group]
        spread[group] = {m: round(max(r["fake_probability"][m] for r in rows)
                                  - min(r["fake_probability"][m] for r in rows), 4)
                         for m in models}
    b3, b4 = (next(r for r in results if r["id"] == i) for i in ("B3", "B4"))
    spread["negation"] = {m: round(abs(b4["fake_probability"][m] - b3["fake_probability"][m]), 4)
                          for m in models}
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Synthetic articles about a fictional town; not real news. "
                "One article per condition, so the results are illustrations.",
        "models": models,
        "cases": results,
        "texts": {c["id"]: c["text"] for c in CASES},
        "spread": spread,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(MODELS_DIR / "robustness.json"))
    out = parser.parse_args().out
    data = run()
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    for row in data["cases"]:
        print(f"{row['id']} {row['label']:<36}",
              " ".join(f"{m[:6]}={p:.3f}" for m, p in row["fake_probability"].items()))
    print("spread (max - min P(FAKE)):", json.dumps(data["spread"]))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
