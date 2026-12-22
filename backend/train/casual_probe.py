"""Casual probe: the same facts written as a news-agency report and as a
casual personal message, each in a true and a false version.

The style models were trained on articles labelled by their publisher, so they
learn how reliable and unreliable sites write. This probe shows what that means
for a reader: a casual message is judged by its informal wording, whether it is
true or not, and a wire report is judged REAL even when its key claim is false.
The claim check is run on the same texts twice for the casual messages: as
served (a conversational text is read without its personal framing,
config.INFORMAL, see app/services/text_profile.py) and without that handling,
as before it existed.

The texts are SYNTHETIC, written for this project about
well-known, stable facts; the wire reports imitate the form of an agency
report, they are not real reports. The claim check uses the served settings and
the API's own evidence cache (data/cache/), like train/demo.py, so the API then
answers these texts offline too. Run from backend/; needs requirements-dl.txt
and python -m data.download_claim_models, and internet access the first time:

    python -m train.casual_probe     # -> ml_models/casual_probe.json
"""

import json
import time
from datetime import UTC, datetime

from app.services import text_profile
from app.services.claims import config
from app.services.claims.verify import NOT_ENOUGH_EVIDENCE, SUPPORTED
from train.common import MODELS_DIR
from train.eval_claims import make_checker, style_scores

RESULTS_PATH = MODELS_DIR / "casual_probe.json"
BUDGET_S = 3600  # the first run waits for every paced request
CACHE_MAX_AGE_DAYS = 3650

# The words that identify each fact's key claim in the checked text, in both
# the true and the false version and in both styles.
KEY_PHRASES = {
    "eiffel": "eiffel tower was completed in",
    "everest": "is the highest mountain on earth",
    "moon": "first person to walk on the moon",
    "titanic": "titanic sank in",
    "einstein": "received the nobel prize in physics",
    "canberra": "is the capital of australia",
    "vaccine": "mmr vaccine",
    "berlin": "berlin wall fell in",
}

FACTS = [
    # (id, wire_true, wire_false, casual_true, casual_false)
    (
        "eiffel",
        "PARIS (Reuters) - City officials on Tuesday announced a restoration of the Eiffel Tower's paint before the summer season. The Eiffel Tower was completed in 1889 for the World's Fair. The work is expected to take eight months, a spokeswoman said.",
        "PARIS (Reuters) - City officials on Tuesday announced a restoration of the Eiffel Tower's paint before the summer season. The Eiffel Tower was completed in 1923 for the Olympic Games. The work is expected to take eight months, a spokeswoman said.",
        "ok so my friend was telling me about her paris trip lol. apparently the eiffel tower was completed in 1889 for the world's fair, i had no idea it was that old!! anyway she said the view is insane, you guys have to go",
        "ok so my friend was telling me about her paris trip lol. apparently the eiffel tower was completed in 1923 for the olympic games, i had no idea!! anyway she said the view is insane, you guys have to go",
    ),
    (
        "everest",
        "KATHMANDU (Reuters) - Nepal will raise climbing fees for foreign mountaineers from next spring, the tourism ministry said on Monday. Mount Everest is the highest mountain on Earth. The ministry said the extra income would pay for waste removal on the mountain.",
        "KATHMANDU (Reuters) - Nepal will raise climbing fees for foreign mountaineers from next spring, the tourism ministry said on Monday. K2 is the highest mountain on Earth. The ministry said the extra income would pay for waste removal on the mountain.",
        "Honestly I keep forgetting this stuff but my cousin reminded me last night that Mount Everest is the highest mountain on Earth. He wants to climb it someday, which is totally crazy if you ask me lol",
        "Honestly I keep forgetting this stuff but my cousin reminded me last night that K2 is the highest mountain on Earth. He wants to climb it someday, which is totally crazy if you ask me lol",
    ),
    (
        "moon",
        "WASHINGTON (Reuters) - NASA on Thursday marked the anniversary of the first crewed Moon landing with an exhibition in Washington. Neil Armstrong became the first person to walk on the Moon in 1969. The exhibition opens to the public next week.",
        "WASHINGTON (Reuters) - NASA on Thursday marked the anniversary of the first crewed Moon landing with an exhibition in Washington. Buzz Aldrin became the first person to walk on the Moon in 1975. The exhibition opens to the public next week.",
        "Watched a documentary with my dad yesterday and wow. Neil Armstrong became the first person to walk on the Moon in 1969, and they did it with computers weaker than my phone!! Seriously, go watch it",
        "Watched a documentary with my dad yesterday and wow. Buzz Aldrin became the first person to walk on the Moon in 1975, and they did it with computers weaker than my phone!! Seriously, go watch it",
    ),
    (
        "titanic",
        "LONDON (Reuters) - An auction house in London will sell a deck chair recovered from the wreck of the Titanic next month, it said on Wednesday. The Titanic sank in 1912 after striking an iceberg. The chair is expected to fetch up to 100,000 pounds.",
        "LONDON (Reuters) - An auction house in London will sell a deck chair recovered from the wreck of the Titanic next month, it said on Wednesday. The Titanic sank in 1931 after a fire in its engine room. The chair is expected to fetch up to 100,000 pounds.",
        "so my history teacher went off today about the titanic haha. the titanic sank in 1912 after striking an iceberg, and like 1500 people died, which is so sad. anyway we have a quiz friday ugh",
        "so my history teacher went off today about the titanic haha. the titanic sank in 1931 after a fire in its engine room, and like 1500 people died, which is so sad. anyway we have a quiz friday ugh",
    ),
    (
        "einstein",
        "STOCKHOLM (Reuters) - The Nobel Foundation on Friday opened an exhibition of early prize documents. Albert Einstein received the Nobel Prize in Physics for his explanation of the photoelectric effect. The exhibition runs until March.",
        "STOCKHOLM (Reuters) - The Nobel Foundation on Friday opened an exhibition of early prize documents. Albert Einstein received the Nobel Prize in Physics for his theory of relativity. The exhibition runs until March.",
        "Fun fact my roommate told me and I didn't believe her: Albert Einstein received the Nobel Prize in Physics for his explanation of the photoelectric effect, not for relativity! I literally googled it and she's right lol",
        "Fun fact my roommate told me and I totally believe her: Albert Einstein received the Nobel Prize in Physics for his theory of relativity! Makes sense, it's his most famous thing lol",
    ),
    (
        "canberra",
        "CANBERRA (Reuters) - Australia's parliament will sit for an extra week in February to pass the budget, the government said on Monday. Canberra is the capital of Australia. Opposition lawmakers criticised the schedule.",
        "SYDNEY (Reuters) - Australia's parliament will sit for an extra week in February to pass the budget, the government said on Monday. Sydney is the capital of Australia. Opposition lawmakers criticised the schedule.",
        "Ngl I always thought it was Sydney but my Aussie mate told me Canberra is the capital of Australia. Who even knew?? Anyway he says the coffee there is great",
        "My mate who's never even been there keeps telling everyone that Sydney is the capital of Australia. I mean it's the biggest city so it makes sense right? Anyway he says the coffee there is great",
    ),
    (
        "vaccine",
        "GENEVA (Reuters) - The World Health Organization on Tuesday urged countries to restore childhood vaccination rates. Large studies have found no link between the MMR vaccine and autism. Measles cases rose sharply last year, the agency said.",
        "GENEVA (Reuters) - The World Health Organization on Tuesday urged countries to restore childhood vaccination rates. The MMR vaccine causes autism in children, a new review found. Measles cases rose sharply last year, the agency said.",
        "my sister is a nurse and she says people really need to stop with the vaccine conspiracies. large studies have found no link between the MMR vaccine and autism, like zero. please get your kids vaccinated!!",
        "my sister's friend says the MMR vaccine causes autism in children and that doctors are hiding it. idk, it sounds scary, I'm def asking more questions before my kid gets it",
    ),
    (
        "berlin",
        "BERLIN (Reuters) - Berlin will hold a free concert at the Brandenburg Gate to mark the anniversary of German reunification. The Berlin Wall fell in 1989. Organisers expect more than 100,000 visitors.",
        "BERLIN (Reuters) - Berlin will hold a free concert at the Brandenburg Gate to mark the anniversary of German reunification. The Berlin Wall fell in 1979. Organisers expect more than 100,000 visitors.",
        "grandpa told the whole story again at dinner haha. the berlin wall fell in 1989 and he was actually there with a hammer!! he still has a piece of it in a drawer, so cool",
        "grandpa told the whole story again at dinner haha. the berlin wall fell in 1979 and he was actually there with a hammer!! he still has a piece of it in a drawer, so cool",
    ),
]



def cases():
    out = []
    for fact, wire_true, wire_false, casual_true, casual_false in FACTS:
        out += [
            {"id": f"{fact}/wire/true", "fact": fact, "style": "wire", "true": True, "text": wire_true},
            {"id": f"{fact}/wire/false", "fact": fact, "style": "wire", "true": False, "text": wire_false},
            {"id": f"{fact}/casual/true", "fact": fact, "style": "casual", "true": True, "text": casual_true},
            {"id": f"{fact}/casual/false", "fact": fact, "style": "casual", "true": False, "text": casual_false},
        ]
    return out


def key_claim(case, result):
    """The first checked claim that states the case's key fact, or None if the
    extractor took no such claim."""
    phrase = KEY_PHRASES[case["fact"]]
    for claim in result["claims"]:
        if phrase in " ".join(claim["checked"].lower().split()):
            return claim
    return None


def outcome(case, claim):
    """right / wrong / undecided / not_extracted for the key claim."""
    if claim is None:
        return "not_extracted"
    if claim["verdict"] == NOT_ENOUGH_EVIDENCE:
        return "undecided"
    return "right" if (claim["verdict"] == SUPPORTED) == case["true"] else "wrong"


def key_row(case, result):
    claim = key_claim(case, result)
    top = (claim or {}).get("evidence") or [{}]
    return {
        "checked": claim and claim["checked"],
        "verdict": claim and claim["verdict"],
        "conflict": bool(claim and claim["conflict"]),
        "outcome": outcome(case, claim),
        "evidence_title": top[0].get("title"),
        "similarity": top[0].get("similarity"),
        "entailment": top[0].get("entailment"),
        "contradiction": top[0].get("contradiction"),
        "claims": len(result["claims"]),
        "informal": result["summary"].get("informal", False),
    }


def summarize(rows, models):
    summary = {}
    for style in ("wire", "casual"):
        for truth in (True, False):
            group = [r for r in rows if r["style"] == style and r["true"] == truth]
            name = f"{style}_{'true' if truth else 'false'}"
            summary[name] = {
                "articles": len(group),
                "style_fake_verdicts": {m: sum(r["p_fake"][m] >= 0.5 for r in group) for m in models},
                "style_mean_p_fake": {m: round(sum(r["p_fake"][m] for r in group) / len(group), 3) for m in models},
                "claim_check": _outcomes(group, "claim_check"),
            }
            if style == "casual":
                summary[name]["claim_check_without_informal"] = _outcomes(group, "claim_check_without_informal")
    return summary


def _outcomes(group, key):
    counts = {o: 0 for o in ("right", "wrong", "undecided", "not_extracted")}
    for row in group:
        counts[row[key]["outcome"]] += 1
    return counts


def run(path=RESULTS_PATH, checker=None, settings=None, models=None, score=None):
    """checker/settings and models/score can be replaced (the tests use fakes)."""
    if models is None:
        from app.services.model_manager import MODEL_NAMES, MODELS, load_models

        load_models()
        models = [m for m in MODEL_NAMES if m in MODELS]
    if checker is None:
        checker, _, settings = make_checker(BUDGET_S, config.CACHE_DIR, CACHE_MAX_AGE_DAYS)
    score = score or style_scores

    rows = []
    for case in cases():
        started = time.perf_counter()
        row = {**{k: case[k] for k in ("id", "fact", "style", "true")},
               "text_profile": text_profile.profile(case["text"]),
               "p_fake": score(case["text"], models),
               "claim_check": key_row(case, checker.check(case["text"]))}
        if case["style"] == "casual":
            served = config.INFORMAL
            config.INFORMAL = False
            try:
                row["claim_check_without_informal"] = key_row(case, checker.check(case["text"]))
            finally:
                config.INFORMAL = served
        row["seconds"] = round(time.perf_counter() - started, 1)
        rows.append(row)
        print(f"{case['id']:<22} {row['text_profile']['kind']:<14} "
              + " ".join(f"{m[:6]}={p:.2f}" for m, p in row["p_fake"].items())
              + f" | {row['claim_check']['outcome']}"
              + (f" (without: {row['claim_check_without_informal']['outcome']})" if case["style"] == "casual" else ""),
              flush=True)

    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": ("SYNTHETIC texts written for this project about well-known facts, each "
                 "fact as a wire report and as a casual message, in a true and a false version. "
                 "p_fake = P(unreliable-source style) per style model; claim_check = the key claim's "
                 "verdict as served; claim_check_without_informal = with CLAIM_INFORMAL=0. outcome: "
                 "right (SUPPORTED a true or CONTRADICTED a false claim), wrong, undecided "
                 "(NOT_ENOUGH_EVIDENCE) or not_extracted (the key claim was not checked)."),
        "models": models,
        "settings": settings,
        "summary": summarize(rows, models),
        "cases": rows,
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    run()
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
