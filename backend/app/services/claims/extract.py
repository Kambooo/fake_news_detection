"""Pick the check-worthy claims of an article.

Rule-based, so every decision can be explained:

1. **Sentences.** The original text is split at line breaks (a headline has no
   full stop) and each block into sentences with NLTK's pretrained English
   Punkt model, which knows abbreviations such as "U.S.", "Mr." and "Jan.";
   TITLE_ABBREVIATIONS adds titles it lacks, such as "Gov.". Offsets point into the text as pasted, so the UI highlights exactly what
   the user wrote. A leading dateline ("WASHINGTON (Reuters) - ") is left out
   of the first sentence; with the clean-up of module version 1.1
   (config.CLEANUP), also one written with a hyphen ("KATHMANDU - ", "NEW
   YORK (AP) - "), and at the start of any line (after a headline).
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
   that it was...") is skipped. The clean-up (config.CLEANUP) adds findings
   ("X has found that Y", "Y, a study showed"), an attribution followed by a
   clause ("Y, X said on Friday, adding that..."), and framing before a colon
   ("Scientists admit the truth: Y", "BREAKING: Y").
4. **Selection.** Sentences with more kinds of signal (name, number, date)
   come first, earlier sentences first among equals; at most MAX_CLAIMS are
   kept, returned in text order. Repeated sentences are checked once.
"""

import re
from dataclasses import dataclass, field

from app.services import text_profile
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
    informal: bool = False  # from a conversational text (config.INFORMAL)


@dataclass
class Extraction:
    claims: list[Claim]
    sentences: int  # sentences in the article
    candidates: int  # check-worthy sentences before the MAX_CLAIMS cut
    skipped: dict[str, int] = field(default_factory=dict)
    informal: bool = False  # the text was conversational and config.INFORMAL on


_BLOCK = re.compile(r"[^\n]+")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’.&-][A-Za-z0-9]+)*")
_QUOTES_OPEN = "\"“‘'"
_QUOTES_CLOSE = "\"”’'"


# The clean-up's dateline (config.CLEANUP): a place in capitals, perhaps an
# agency in brackets, then a dash or a hyphen between spaces ("KATHMANDU - ",
# "NEW YORK (AP) - "). preprocessing.py removes only "(Reuters)" datelines and
# dash datelines without brackets, and it must stay as the style models were
# trained, so this one is the claim check's own.
_HYPHEN_DATELINE = re.compile(
    r"^\s*[A-Z][A-Z .,'’/-]{2,40}?(?:\s*\([^()\n]{1,30}\))?\s*(?:[—–]|\s-{1,2}(?=\s))\s*"
)


def _dateline_length(text):
    """Characters of the leading dateline, as preprocessing.strip_dateline
    removes; with the clean-up, also one written with a hyphen."""
    match = REUTERS_DATELINE.match(text)
    length = match.end() if match else 0
    other = OTHER_DATELINE.match(text[length:])
    length += other.end() if other else 0
    if config.CLEANUP and not length:
        hyphen = _HYPHEN_DATELINE.match(text)
        length = hyphen.end() if hyphen else 0
    return length


def sentence_spans(text):
    """(start, end) of every sentence in text; the leading dateline is excluded.
    With the clean-up, a dateline at the start of any line, found within that
    line (the Reuters pattern alone also takes a headline line before it:
    "Senate Passes Tax Bill\nWASHINGTON (Reuters) - ")."""
    skip = 0 if config.CLEANUP else _dateline_length(text)
    tokenizer = sentence_tokenizer()
    spans = []
    for block in _BLOCK.finditer(text):
        floor = skip
        if config.CLEANUP:
            floor = block.start() + _dateline_length(block.group())
        for start, end in tokenizer.span_tokenize(block.group()):
            start, end = max(start + block.start(), floor), end + block.start()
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
def _leading(verb):
    return re.compile(
        r"^(?P<speaker>[^\"“”:;]{1,100}?)\s+" + verb + r"\b" + _ADDRESSEE + _WHEN
        + r"(?:\s+that\s+|\s*:\s*)(?P<content>\S.*)$",
        re.DOTALL,
    )


_ACCORDING = r"according\s+to\s+[^,;:\"“”]{1,80}?"
_SPEAKER = r"(?:[^,;:\"“”]{1,80}?\s+)?"
_LEADING_SPEECH = _leading(_SPEECH_VERB)
_TRAILING_SPEECH = re.compile(
    r"^(?P<content>.+?)(?:,\s+|(?<=[\"”])\s+)(?:" + _ACCORDING + r"|" + _SPEAKER + _SPEECH_VERB
    + r"\b(?:\s+[^,;:\"“”]{1,60}?)?)\s*[.!]?\s*$",
    re.DOTALL,
)

# --- Clean-up of reported speech (module version 1.1, config.CLEANUP) ---

# Findings read like reported speech: "X has found that Y", "Y, a poll showed".
_FINDING_VERB = (
    r"(?:found|finds|showed|shows|shown|concluded|concludes|admitted|admits|admit"
    r"|discovered|discovers|estimated|estimates|determined|determines)"
)
_REPORTING_VERB = r"(?:" + _SPEECH_VERB + r"|" + _FINDING_VERB + r")"
# All that may follow the verb of a finding at the end of a sentence, or of an
# attribution followed by a clause: a time or a place ("a poll showed on
# Sunday"). Anything else belongs to the sentence ("two fishermen were found
# dead", "said 17 people had been admitted with injuries, ...").
_WHEN_TAIL = (
    r"(?:\s+(?:on|in|at|during|late|earlier|last|this|after|before)"
    r"\s+[\w’'-]+(?:\s+[\w’'-]+){0,3}?)?"
)
# Not after a form of "be": "...is nowhere to be found", "...since lead was found".
_ACTIVE = r"(?<!\bbe\s)(?<!\bis\s)(?<!\bwas\s)(?<!\bwere\s)(?<!\bare\s)(?<!\bbeen\s)"
_TRAILING_CLEANUP = re.compile(
    r"^(?P<content>.+?)(?:,\s+|(?<=[\"”])\s+)(?:" + _ACCORDING + r"|" + _SPEAKER + _SPEECH_VERB
    + r"\b(?:\s+[^,;:\"“”]{1,60}?)?|" + _SPEAKER + _ACTIVE + _FINDING_VERB + r"\b" + _WHEN_TAIL
    + r")\s*[.!]?\s*$",
    re.DOTALL,
)
# An attribution followed by a participle clause: "Y, a panel said on
# Wednesday, revising a figure it gave in 1990."
_TRAILING_CLAUSE = re.compile(
    r"^(?P<content>.+?),\s+(?:" + _ACCORDING + r"|" + _SPEAKER + _ACTIVE + _REPORTING_VERB + r"\b"
    + _WHEN_TAIL + r"),\s+[a-z]+ing\b[^\"“”]*$",
    re.DOTALL,
)
_LEADING_CLEANUP = _leading(_REPORTING_VERB)
# Framing before a colon: "Scientists admit the truth: Y", "BREAKING: Y".
_FRAMING = re.compile(r"^(?P<frame>[^\"“”:;]{1,100}?)\s*:\s+(?P<content>\S.*)$", re.DOTALL)
_REPORTING = re.compile(r"\b" + _REPORTING_VERB + r"\b", re.IGNORECASE)
# A report that is denied or hedged keeps its frame: "There is no way a jury
# would have determined that Y" does not claim Y. ("may" in lower case only:
# Theresa May.)
_HEDGE = re.compile(
    r"(?i:\b(?:not|no|never|nobody|none|neither|nor|would|could|might)\b)|\bmay\b|n[’']t\b"
)


def _hedged(frame):
    """A hedge word in the frame's last part: "Asked whether he would run, X
    said: Y" is a report of Y; "Nobody has found that Y" is not."""
    return bool(_HEDGE.search(frame.rsplit(",", 1)[-1]))


def _cleanup_match(sentence):
    """The clean-up's match with a "content" group, or None."""
    match = _TRAILING_CLEANUP.match(sentence) or _TRAILING_CLAUSE.match(sentence)
    if match:
        return match
    match = _LEADING_CLEANUP.match(sentence)
    return match if match and not _hedged(match.group("speaker")) else None


def _framing(sentence):
    """The match of "frame: Y" whose frame has a reporting verb or is a label
    in capitals of up to 3 words ("BREAKING NEWS"), and is not hedged."""
    match = _FRAMING.match(sentence)
    if not match:
        return None
    frame = match.group("frame")
    label = frame.isupper() and len(words(frame)) <= 3
    return match if (label or _REPORTING.search(frame)) and not _hedged(frame) else None


def reported_content(sentence):
    """Y for "X said that Y", "X said: Y", "Y, X said" or "Y, according to X"
    (with the clean-up, also findings, an attribution followed by a clause and
    framing before a colon); otherwise the sentence itself."""
    if config.CLEANUP:
        match = _cleanup_match(sentence)
        framed = None if match else _framing(sentence)
        if framed:  # "BREAKING: Officials said that Y" -> Y
            match = _cleanup_match(framed.group("content")) or framed
    else:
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


# --- Conversational text (config.INFORMAL) ---
# Only for texts that services/text_profile.py calls conversational, so news
# articles are extracted exactly as before. A chat message wraps a claim in a
# personal frame ("my cousin told me that Y", "I heard that Y"), opens with a
# filler ("ok so", "apparently") and ends with a personal aside (", i had no
# idea!!"). The frame is a report like "X said that Y", so Y is checked.

_FILLER = re.compile(
    r"^(?:(?:ok(?:ay)?|so|well|honestly|apparently|basically|anyway|ngl|tbh|lol|omg|wow|btw"
    r"|fun\s+fact|seriously|literally|like|yeah|guys|hey)\b[\s,:.!-]*)+",
    re.IGNORECASE,
)
_PERSONAL_REPORT = re.compile(
    r"\b(?:my|our)\b[^.!?\"“”:]{0,60}?\b(?:told|tells|telling|reminded|reminds|says|said|explained"
    r"|explains|swears|swore|mentioned)\b(?:\s+(?:me|us|everyone|everybody|people))?"
    r"(?:\s+(?:today|yesterday|tonight|again|last\s+\w+|this\s+\w+))?(?:\s+that\b|\s*:)?\s+"
    r"(?P<content>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
_HEARD = re.compile(
    r"\b(?:i|we)\s+(?:just\s+|recently\s+)?(?:heard|read|learned|learnt|saw|found\s+out)\b"
    r"(?:\s+(?:somewhere|online|today|yesterday|recently))?\s+that\s+(?P<content>\S.*)$"
    r"|\bdid\s+(?:you|u)\s+know\s+(?:that\s+)?(?P<asked>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
# Where an aside may begin: a comma, a dash, or "and"/"but"/"which"/"so".
_ASIDE = re.compile(r"\s*(?:,|\s[-–—]\s)\s*|\s+(?:and|but|which|so)\s+", re.IGNORECASE)
# An aside is personal (and left out) if it speaks of the writer or the reader,
# starts over with a pronoun, chats or only comments ("which is so sad").
_PERSONAL_ASIDE = re.compile(
    r"\b(?:i|me|my|you|your|we|us|our|he|she|they|it|him|her|them|this|that|lol|lmao|haha+"
    r"|omg|like|crazy|insane|sad|cool|wow|anyway|right)\b|^which\b",
    re.IGNORECASE,
)
_TRAILING_CHAT = re.compile(r"[\s,]*(?:\b(?:lol|lmao|haha+|omg|ngl|tbh)\b[\s!.?]*)+$", re.IGNORECASE)
_LOWER_I = re.compile(r"\bi(?:['’](?:m|ve|d|ll))?\b")


def _strip_personal_frame(sentence):
    """Y of "...my X told me (that) Y", "I heard that Y", "did you know Y" or
    "<personal words>: Y", without a leading filler; else the sentence
    without the filler."""
    text = _FILLER.sub("", sentence.strip())
    head, colon, tail = text.partition(": ")
    if colon and tail and (_PERSONAL_ASIDE.search(head) or _FIRST_PERSON.search(head)):
        text = tail
    else:
        match = _PERSONAL_REPORT.search(text) or _HEARD.search(text)
        if match:
            text = match.group("content") if match.groupdict().get("content") else match.group("asked")
    text = _TRAILING_CHAT.sub("", _FILLER.sub("", text.strip())).strip()
    return text[:1].upper() + text[1:] if text else text


def _without_personal_asides(text):
    """text without the personal asides at its end: ", i had no idea!!",
    "and he was there", ", which is so sad"."""
    cuts = [m.start() for m in _ASIDE.finditer(text)]
    end = len(text)
    for cut in reversed(cuts):
        aside = _ASIDE.sub(" ", text[cut:end], count=1).strip()
        if not _PERSONAL_ASIDE.search(aside):
            break
        end = cut
    return text[:end].strip().rstrip(",;:-–— ")


def _rules(checked, informal=False):
    """The skip reason for a checked text, or None if it passes. In chat, "i"
    is written in lower case."""
    if _question(checked):
        return "question"
    if _quote_only(checked):
        return "quote"
    if _OPINION.search(checked):
        return "opinion"
    if _first_person(checked) or (informal and _LOWER_I.search(checked)):
        return "first_person"
    if _PRONOUN_START.match(checked):
        return "pronoun"
    if len(words(checked)) < config.MIN_CONTENT_WORDS:
        return "too_short"
    if not signals(checked):
        return "no_signal"
    return None


def judge_informal(sentence):
    """judge() for a sentence of a conversational text: the personal frame,
    fillers and a personal aside at the end are left out of the checked text,
    which then passes the same rules."""
    count = len(words(sentence))
    if count < config.MIN_CLAIM_WORDS:
        return None, "too_short"
    if count > config.MAX_CLAIM_WORDS:
        return None, "too_long"
    checked = _without_personal_asides(_strip_personal_frame(sentence))
    reason = _rules(checked, informal=True)
    if reason:
        return None, reason
    return checked, signals(checked)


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
    informal = config.INFORMAL and text_profile.profile(text)["kind"] == "conversational"
    spans = sentence_spans(text)
    candidates, skipped, seen = [], {}, set()
    for start, end in spans:
        sentence = text[start:end]
        checked, found = judge_informal(sentence) if informal else judge(sentence)
        if checked is None:
            skipped[found] = skipped.get(found, 0) + 1
            continue
        key = " ".join(checked.lower().split())
        if key in seen:
            skipped["repeated"] = skipped.get("repeated", 0) + 1
            continue
        seen.add(key)
        candidates.append(Claim(sentence, start, end, checked, found, informal))

    ranked = sorted(candidates, key=lambda c: (-len(c.signals), c.start))[:max_claims]
    return Extraction(
        claims=sorted(ranked, key=lambda c: c.start),
        sentences=len(spans),
        candidates=len(candidates),
        skipped=dict(sorted(skipped.items())),
        informal=informal,
    )
