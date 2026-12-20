"""The number check (module version 1.1, config.NUMBER_CHECK): a passage about
the claim's subject that gives another value of the same quantity.

NLI models read numbers poorly: in the diagnosis of the fixed test articles,
the passage "the Survey of India ... 8,847.73 m" got P(contradiction) 0.195
against "Mount Everest is 6,120 metres tall, making it lower than Aconcagua".
This rule compares the values themselves, and the result says so beside the
NLI scores, never hidden in them.

Three kinds of value, each compared only with a value of the same quantity:

- **Lengths** (m, km, ft, mi; converted to metres) when the claim and the
  passage sentence name the same property: height, length, depth or width.
  Values within LENGTH_TOLERANCE (relative) of each other are the same.
- **Temperatures** (°C, °F; converted to °C) of the same property: boiling or
  freezing point. The same within TEMPERATURE_TOLERANCE_C.
- **Years of an event**: "<event> in <year>" in the claim ("fell in 1975",
  "was born in 1965"; the event word a past participle or past tense), and
  a passage sentence with the same event word and a year.

A passage sentence counts only if it is about the claim's subject: it names
it, or it starts with He, She, It or They on a page titled with one of the
claim's names; and no other name stands before the value ("It remained the
tallest structure until the Chrysler Building was completed in 1930" says
nothing about the tower's own completion). The check finds a mismatch when
such sentences give values of the same quantity and none is the claim's
(for years, the claim's year appears nowhere in the passage either).
"""

import re
from dataclasses import dataclass

from app.services.claims.extract import is_name, sentence_tokenizer, words
from app.services.preprocessing import STOP_WORDS

LENGTH_TOLERANCE = 0.10  # relative: rounding, older surveys ("about 8,800 m")
TEMPERATURE_TOLERANCE_C = 2.0

_METRES = {
    "m": 1.0, "metre": 1.0, "metres": 1.0, "meter": 1.0, "meters": 1.0,
    "km": 1000.0, "kilometre": 1000.0, "kilometres": 1000.0, "kilometer": 1000.0,
    "kilometers": 1000.0,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
}
_PROPERTIES = {
    "height": {"tall", "taller", "tallest", "height", "high", "higher", "highest", "elevation",
               "altitude"},
    "length": {"long", "longer", "longest", "length"},
    "depth": {"deep", "deeper", "deepest", "depth"},
    "width": {"wide", "wider", "widest", "width"},
    "boiling point": {"boil", "boils", "boiling", "boiled"},
    "freezing point": {"freeze", "freezes", "freezing", "froze", "melt", "melts", "melting"},
}
_KIND_OF = {"height": "length", "length": "length", "depth": "length", "width": "length",
            "boiling point": "temperature", "freezing point": "temperature"}

_NUMBER = r"(?<![\w.,$£€])(?P<number>[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
_LENGTH = re.compile(_NUMBER + r"(?:\s*-\s*|\s*)(?P<unit>"  # "8,848 m", "the 8,848-metre peak"
                     + "|".join(sorted(_METRES, key=len, reverse=True)) + r")\b", re.IGNORECASE)
_TEMPERATURE = re.compile(
    _NUMBER + r"\s*(?:°\s*|º\s*|degrees?\s+)(?P<unit>Celsius|centigrade|Fahrenheit|C|F)\b"
)
_YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d\b")
_MONTH = (r"(?:January|February|March|April|May|June|July|August|September|October|November"
          r"|December)")
# "fell in 1975", "was born on 2 November 1965", "opened in March 2016"
_EVENT_YEAR = re.compile(
    r"\b(?P<event>[A-Za-z]+)\s+(?:in|on|since|until|by)\s+(?:\d{1,2}\s+" + _MONTH + r"\s+|"
    + _MONTH + r"\s+(?:\d{1,2},?\s+)?)?(?P<year>(?:1[5-9]|20)\d\d)\b"
)
# Past tense or participle forms that do not end in -ed.
_IRREGULAR = {
    "born", "fell", "fallen", "won", "began", "begun", "became", "built", "wrote", "written",
    "sold", "made", "held", "took", "taken", "rose", "risen", "grew", "grown", "broke", "broken",
    "left", "led", "met", "ran", "lost", "sank", "sunk", "struck", "shot", "spent", "went", "came",
    "gave", "given", "fought", "sang", "sung", "drew", "drawn", "flew", "flown", "froze", "frozen",
    "hit", "set", "shut", "split", "won", "wore", "worn", "sent", "brought", "bought", "caught",
    "taught", "thought", "found", "laid", "paid", "said", "told", "kept", "slept", "swept", "won",
}
_UNIT_WORDS = {"c", "f", "k", "celsius", "fahrenheit", "centigrade"}  # "100 °C": no name
_PRONOUN_START = re.compile(r"^\s*(?:He|She|It|They)\b")
_ITS_START = re.compile(r"^\s*(?:He|She|It|They|Its)\b")  # "Its elevation of 8,848 m": not for years


@dataclass(frozen=True)
class Value:
    kind: str  # "length", "temperature" or "year"
    amount: float  # metres, degrees Celsius, the year
    text: str  # as written
    start: int  # offset in its sentence


def _number(text):
    return float(text.replace(",", "").replace("−", "-"))


def _properties(sentence):
    tokens = {w.lower() for w in words(sentence)}
    return {name for name, cue in _PROPERTIES.items() if tokens & cue}


def measurements(sentence):
    """The lengths and temperatures in a sentence."""
    found = []
    for match in _LENGTH.finditer(sentence):
        unit = match.group("unit").lower()
        if unit == "m" and match.group("unit") == "M":  # "$5 M": millions
            continue
        found.append(Value("length", _number(match.group("number")) * _METRES[unit],
                           match.group().strip(), match.start()))
    for match in _TEMPERATURE.finditer(sentence):
        amount = _number(match.group("number"))
        if match.group("unit")[0] == "F":
            amount = (amount - 32) * 5 / 9
        found.append(Value("temperature", amount, match.group().strip(), match.start()))
    return found


def _event_word(word):
    word = word.lower()
    if word in STOP_WORDS:
        return None
    if word in _IRREGULAR or (word.endswith("ed") and len(word) > 4):
        return word
    return None


def _stem(word):
    """Crude: "released", "releases", "release" -> "releas"."""
    word = word.lower()
    for suffix in ("ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def subject_words(names):
    """Lower-case content words of the names a claim is about."""
    return {w.lower() for name in names for w in words(name) if w.lower() not in STOP_WORDS}


def _about_the_subject(sentence, value, about, on_subject_page):
    """Does the sentence speak of the subject, with no other name before the value?"""
    tokens = words(sentence[:value.start])
    if any(is_name(w, i == 0) and w.lower() not in about and w.lower() not in _UNIT_WORDS
           for i, w in enumerate(tokens)):
        return False
    if {w.lower() for w in words(sentence)} & about:
        return True
    start = _PRONOUN_START if value.kind == "year" else _ITS_START
    return on_subject_page and bool(start.match(sentence))


@dataclass(frozen=True)
class ClaimValue:
    value: Value
    properties: frozenset  # for lengths and temperatures
    event: str | None = None  # for years


def claim_values(claim):
    """What the claim says that the check can compare."""
    properties = frozenset(_properties(claim))
    found = [ClaimValue(v, frozenset(p for p in properties if _KIND_OF[p] == v.kind))
             for v in measurements(claim)]
    found = [c for c in found if c.properties]
    for match in _EVENT_YEAR.finditer(claim):
        event = _event_word(match.group("event"))
        if event:
            year = match.group("year")
            found.append(ClaimValue(Value("year", float(year), year, match.start("year")),
                                    frozenset(), event))
    return found


def _sentences(text):
    return [text[a:b] for a, b in sentence_tokenizer().span_tokenize(text)]


def check(claim, passage, names, on_subject_page):
    """The first value of the claim that the passage contradicts, as
    {kind, property, claim, passage}, or None.

    names: what the claim is about (its subject, else its names); on_subject_page:
    the passage comes from a page titled with one of the claim's names."""
    about = subject_words(names)
    if not about:
        return None
    sentences = _sentences(passage)
    for wanted in claim_values(claim):
        seen, prop = [], wanted.event
        for sentence in sentences:
            if wanted.value.kind == "year":
                if not any(_stem(w) == _stem(wanted.event) for w in words(sentence)):
                    continue
                values = [Value("year", float(m.group()), m.group(), m.start())
                          for m in _YEAR.finditer(sentence)]
            else:
                shared = wanted.properties & _properties(sentence)
                if not shared:
                    continue
                values = [v for v in measurements(sentence) if v.kind == wanted.value.kind]
            values = [v for v in values if _about_the_subject(sentence, v, about, on_subject_page)]
            if values and not seen and wanted.value.kind != "year":
                prop = sorted(shared)[0]
            seen += values
        if not seen or any(_same(wanted.value, v) for v in seen):
            continue
        if wanted.value.kind == "year" and wanted.value.text in passage:
            continue
        return {
            "kind": wanted.value.kind,
            "property": prop,
            "claim": wanted.value.text,
            "passage": list(dict.fromkeys(v.text for v in seen)),
        }
    return None


def _same(a, b):
    if a.kind == "length":
        return abs(a.amount - b.amount) <= LENGTH_TOLERANCE * max(abs(a.amount), abs(b.amount))
    if a.kind == "temperature":
        return abs(a.amount - b.amount) <= TEMPERATURE_TOLERANCE_C
    return a.amount == b.amount
