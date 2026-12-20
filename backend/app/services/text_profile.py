"""Is the input written like a news article?

The style models learned from news articles labelled by their publisher, so on
personal, chat-like writing ("my friend told me ... lol") they mostly measure
how informal it is, not whether it is true. This module flags such text, so the
interface can say that the style verdict does not apply, instead of letting an
informal but true message look like fake news.

Rule-based, so every flag can be explained. A text is "conversational" when at
least two of these signals are present:

- ``first_person``: I, me, my, mine or myself in the OPENING_WORDS first words
  outside quotation marks. A news report opens impersonally; it quotes people
  speaking about themselves later on, and the datasets lost many of the
  quotation marks, so only the opening counts;
- ``personal_relations``: the writer's own family or friends ("my sister",
  "my mate", "my roommate") in the same opening;
- ``chat_words``: chat abbreviations and fillers such as "lol", "omg", "ngl",
  "idk", "haha" (CHAT_WORDS; not "u", which is also the U of "U.S.");
- ``lowercase_starts``: at least half of the sentences (two or more) start
  with a lower-case letter.

The rules were checked on the test splits of ISOT and WELFake
(train/text_profile_check.py, ml_models/text_profile_check.json): the share of
news articles flagged is reported there for each label.
"""

import re

OPENING_WORDS = 40
MIN_SIGNALS = 2

CHAT_WORDS = frozenset(
    "lol lmao lmfao rofl omg omfg haha hahaha hehe ngl idk idc tbh imo imho btw smh ikr bruh "
    "ugh yeah yep nope gonna wanna gotta kinda sorta dunno y'all yall thx pls plz".split()
)

_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
_QUOTED = re.compile(r"[\"“][^\"“”]{0,400}[\"”]")
_FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"})
_RELATIONS = re.compile(
    r"\bmy\s+(?:(?:best|old|older|younger|little|big|aussie|british|american)\s+)?"
    r"(?:friends?|mates?|buddy|pal|bff|roommate|flatmate|cousins?|sisters?|brothers?|mom|mum|dad"
    r"|mother|father|parents|grandma|grandpa|granny|grandmother|grandfather|aunt|uncle|wife"
    r"|husband|boyfriend|girlfriend|partner|kids?|son|daughter|neighbou?r|teacher|coworker"
    r"|colleague|boss|family)\b",
    re.IGNORECASE,
)
_SENTENCE_START = re.compile(r"(?:^|[.!?]+[\"”’)]*\s+|\n+)([A-Za-z])")


def profile(text):
    """{"kind": "news" | "conversational", "signals": [...]} for an input text."""
    unquoted = _QUOTED.sub(" ", text)
    tokens = [t.lower().replace("’", "'") for t in _WORD.findall(unquoted)]
    opening = " ".join(tokens[:OPENING_WORDS])
    found = []
    # "I" as a Roman numeral ("World War I") is rare enough to ignore here
    if any(t in _FIRST_PERSON for t in tokens[:OPENING_WORDS]):
        found.append("first_person")
    if _RELATIONS.search(opening):
        found.append("personal_relations")
    if any(t in CHAT_WORDS for t in tokens):
        found.append("chat_words")
    starts = _SENTENCE_START.findall(text.strip())
    if len(starts) >= 2 and sum(s.islower() for s in starts) * 2 >= len(starts):
        found.append("lowercase_starts")
    return {"kind": "conversational" if len(found) >= MIN_SIGNALS else "news", "signals": found}
