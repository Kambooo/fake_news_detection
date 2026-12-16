"""Pick the check-worthy claims of an article.

Rule-based, so every decision can be explained:

1. **Sentences.** The original text is split at line breaks (a headline has no
   full stop) and each block into sentences with NLTK's pretrained English
   Punkt model, which knows abbreviations such as "U.S.", "Mr." and "Jan.";
   TITLE_ABBREVIATIONS adds titles it lacks, such as "Gov.". Offsets point into the text as pasted, so the UI highlights exactly what
   the user wrote. A leading dateline ("WASHINGTON (Reuters) - ") is left out
   of the first sentence.
2. **Skipped sentences**, with the reason counted:
   - ``boilerplate``: fewer than MIN_CLAIM_WORDS words remain after removing
     the publishing boilerplate of preprocessing.BOILERPLATE_PATTERNS and URLs
     (image credits, "Read more:", tweet embeds). The patterns only decide
     whether to skip: a kept sentence is checked as written, so "told
     Reuters" keeps the word Reuters;
   - ``too_short`` / ``too_long``: fewer than MIN_CLAIM_WORDS or more than
     MAX_CLAIM_WORDS words (longer ones are usually sentences run together);
   - ``question``: ends with a question mark;
   - ``quote``: a direct quotation and nothing else (after dropping "he said");
   - ``opinion``: "I think", "in my view", "should", "ought to";
   - ``first_person``: I, me, my: personal statements an encyclopedia cannot
     confirm ("World War I" is not first person);
   - ``pronoun``: starts with a pronoun ("He said...", "This was..."), which
     cannot be checked out of context;
   - ``no_signal``: no capitalised name, number or date.
3. **Reported speech.** "X said (on Tuesday) that Y", "X said: Y", "Y, X said"
   and "Y, according to X" are checked as Y: the evidence describes events,
   and an encyclopedia rarely records who said what. Y must pass the same
   rules, with at least MIN_CONTENT_WORDS words; a pronoun-led Y ("...said
   that it was...") is skipped.
4. **Selection.** Sentences with more kinds of signal (name, number, date)
   come first, earlier sentences first among equals; at most MAX_CLAIMS are
   kept, returned in text order. Repeated sentences are checked once.
"""

import re
from dataclasses import dataclass, field

from app.services.claims import config
from app.services.preprocessing import (
    BOILERPLATE,
    OTHER_DATELINE,
    REUTERS_DATELINE,
    STOP_WORDS,
    URL_PATTERN,
)

# Titles written before a name that Punkt's English model does not know, so it
# ended a sentence after them ("...and New Jersey Gov. | Chris Christie said").
# It already knows Rep., Sen., Gen., Lt., Col., Maj. and Adm.
TITLE_ABBREVIATIONS = frozenset({
    "gov", "govs", "sens", "gens", "atty", "rev", "hon", "sgt", "capt", "cmdr", "supt",
})

_tokenizer = None


def sentence_tokenizer():
    """NLTK's Punkt model; LookupError if its punkt_tab data is not installed."""
    global _tokenizer
    if _tokenizer is None:
        from nltk.tokenize.punkt import PunktTokenizer

        tokenizer = PunktTokenizer("english")
        tokenizer._params.abbrev_types.update(TITLE_ABBREVIATIONS)
        _tokenizer = tokenizer
    return _tokenizer


@dataclass(frozen=True)
class Claim:
    text: str  # the sentence as written
    start: int  # offsets of the sentence in the original text
    end: int
    checked: str  # what is checked: the sentence, or the reported content Y
    signals: tuple[str, ...]  # name, number, date


@dataclass
class Extraction:
    claims: list[Claim]
    sentences: int  # sentences in the article
    candidates: int  # check-worthy sentences before the MAX_CLAIMS cut
    skipped: dict[str, int] = field(default_factory=dict)


_BLOCK = re.compile(r"[^\n]+")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’.&-][A-Za-z0-9]+)*")
_QUOTES_OPEN = "\"“‘'"
_QUOTES_CLOSE = "\"”’'"


def _dateline_length(text):
    """Characters of the leading dateline, as preprocessing.strip_dateline removes."""
    match = REUTERS_DATELINE.match(text)
    length = match.end() if match else 0
    other = OTHER_DATELINE.match(text[length:])
    return length + (other.end() if other else 0)


def sentence_spans(text):
    """(start, end) of every sentence in text; the leading dateline is excluded."""
    skip = _dateline_length(text)
    tokenizer = sentence_tokenizer()
    spans = []
    for block in _BLOCK.finditer(text):
        for start, end in tokenizer.span_tokenize(block.group()):
            start, end = max(start + block.start(), skip), end + block.start()
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start < end:
                spans.append((start, end))
    return spans


def words(text):
    return _WORD.findall(text)


# --- Signals: what makes a sentence checkable ---

_MONTHS = (
    "january february march april june july august september october "
    "november december"
).split()
_MONTH_ABBREVIATIONS = "jan feb mar apr jun jul aug sep sept oct nov dec".split()
_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_NOT_NAMES = set(_MONTHS) | set(_WEEKDAYS) | {"may", "i"}
_DATE = re.compile(
    r"\b(?:" + "|".join(m.capitalize() for m in _MONTHS) + r")\b"
    r"|\b(?:" + "|".join(m.capitalize() for m in _MONTH_ABBREVIATIONS) + r")\.\s*\d"
    r"|\bMay\s+\d"
    r"|\b(?:1[5-9]|20)\d\d\b"  # a year
)
_NUMBER = re.compile(
    r"\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty"
    r"|thirty|forty|fifty|hundreds?|thousands?|millions?|billions?|trillions?"
    r"|dozens?|percent|half|quarter|double|triple)\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d\b")


def is_name(word, first):
    if not word[0].isalpha() or word.lower() in _NOT_NAMES or word.lower() in STOP_WORDS:
        return False
    if len(word) > 1 and (word.isupper() or "." in word):  # NATO, U.S.
        return True
    return word[0].isupper() and not first


def signals(text):
    """The kinds of checkable content in text: name, number and/or date."""
    tokens = words(text)
    found = []
    if any(is_name(w, i == 0) for i, w in enumerate(tokens)):
        found.append("name")
    if _NUMBER.search(_YEAR.sub(" ", text)):
        found.append("number")
    if _DATE.search(text):
        found.append("date")
    return tuple(found)


# --- Reported speech ---

_SPEECH_VERB = (
    r"(?:said|says|told|tells|claimed|claims|announced|announces|stated|states"
    r"|reported|reports|wrote|writes|tweeted|tweets|added|adds|noted|notes"
    r"|warned|warns|insisted|insists|argued|argues|confirmed|confirms"
    r"|revealed|reveals|alleged|alleges|explained|explains)"
)
# What may stand between the verb and "that": an addressee ("told reporters",
# "told the BBC") and/or a time or place ("on Tuesday", "in a statement").
_ADDRESSEE = (
    r"(?:\s+(?:reporters|journalists|lawmakers|legislators|supporters|the\s+press"
    r"|the\s+media|(?:the\s+)?[A-Z][\w.&’'-]*(?:\s+[A-Z][\w.&’'-]*){0,3}))?"
)
_WHEN = (
    r"(?:,?\s+(?:on|in|at|during|late|earlier|last|this|after|before)"
    r"\s+[\w’'-]+(?:\s+[\w’'-]+){0,3}?,?)?"
)
_LEADING_SPEECH = re.compile(
    r"^(?P<speaker>[^\"“”:;]{1,100}?)\s+" + _SPEECH_VERB + r"\b" + _ADDRESSEE + _WHEN
    + r"(?:\s+that\s+|\s*:\s*)(?P<content>\S.*)$",
    re.DOTALL,
)
_ATTRIBUTION = (
    r"(?:according\s+to\s+[^,;:\"“”]{1,80}?"
    r"|(?:[^,;:\"“”]{1,80}?\s+)?" + _SPEECH_VERB + r"\b(?:\s+[^,;:\"“”]{1,60}?)?)"
)
_TRAILING_SPEECH = re.compile(
    r"^(?P<content>.+?)(?:,\s+|(?<=[\"”])\s+)" + _ATTRIBUTION + r"\s*[.!]?\s*$",
    re.DOTALL,
)


def reported_content(sentence):
    """Y for "X said that Y", "X said: Y", "Y, X said" or "Y, according to X";
    otherwise the sentence itself."""
    match = _TRAILING_SPEECH.match(sentence) or _LEADING_SPEECH.match(sentence)
    if not match:
        return sentence
    content = match.group("content").strip().rstrip(",;").strip()
    if not content:
        return sentence
    return content[0].upper() + content[1:]


# --- Reasons to skip ---

_OPINION = re.compile(
    r"\b(?:I|we)\s+(?:think|believe|feel|hope|guess|suppose|doubt|wonder)\b"
    r"|\bin\s+(?:my|our)\s+(?:opinion|view)\b"
    r"|\b(?:should|shouldn[’']?t|ought\s+to)\b",
    re.IGNORECASE,
)
_FIRST_PERSON = re.compile(r"\b(?:I|[Mm]e|[Mm]y|[Mm]ine|[Mm]yself)\b")
_PRONOUN_START = re.compile(
    r"^[\"“‘']?(?:(?:and|but|so|yet|still|however|also|then|now)\b[\s,]*)?"
    r"(?:he|she|it|they|this|that|these|those|his|her|its|their|him|them|we|us"
    r"|our|you|your)\b",
    re.IGNORECASE,
)


def _first_person(text):
    for match in _FIRST_PERSON.finditer(text):
        if match.group() == "I":
            before = text[:match.start()].split()
            # "World War I", "Henry I": a capitalised word before it, not at the start
            if len(before) > 1 and before[-1][:1].isupper() and before[-1].isalpha():
                continue
        return True
    return False


def _quote_only(text):
    text = text.strip()
    return len(text) > 1 and text[0] in _QUOTES_OPEN and text[-1] in _QUOTES_CLOSE


def _question(text):
    return text.rstrip(" \"”’'").endswith("?")


def judge(sentence):
    """(checked text, signals) for a check-worthy sentence, else (None, reason)."""
    count = len(words(sentence))
    without_boilerplate = BOILERPLATE.sub(" ", URL_PATTERN.sub(" ", sentence))
    if count >= config.MIN_CLAIM_WORDS > len(words(without_boilerplate)):
        return None, "boilerplate"
    if count < config.MIN_CLAIM_WORDS:
        return None, "too_short"
    if count > config.MAX_CLAIM_WORDS:
        return None, "too_long"
    if _question(sentence):
        return None, "question"

    checked = reported_content(sentence)
    if _quote_only(checked):
        return None, "quote"
    if _OPINION.search(checked):
        return None, "opinion"
    if _first_person(checked):
        return None, "first_person"
    if _PRONOUN_START.match(checked):
        return None, "pronoun"
    if len(words(checked)) < config.MIN_CONTENT_WORDS:
        return None, "too_short"
    found = signals(checked)
    if not found:
        return None, "no_signal"
    return checked, found


def extract_claims(text, max_claims=None):
    """The check-worthy claims of an article, at most max_claims, in text order."""
    max_claims = config.MAX_CLAIMS if max_claims is None else max_claims
    spans = sentence_spans(text)
    candidates, skipped, seen = [], {}, set()
    for start, end in spans:
        sentence = text[start:end]
        checked, found = judge(sentence)
        if checked is None:
            skipped[found] = skipped.get(found, 0) + 1
            continue
        key = " ".join(checked.lower().split())
        if key in seen:
            skipped["repeated"] = skipped.get("repeated", 0) + 1
            continue
        seen.add(key)
        candidates.append(Claim(sentence, start, end, checked, found))

    ranked = sorted(candidates, key=lambda c: (-len(c.signals), c.start))[:max_claims]
    return Extraction(
        claims=sorted(ranked, key=lambda c: c.start),
        sentences=len(spans),
        candidates=len(candidates),
        skipped=dict(sorted(skipped.items())),
    )
