import re

import nltk
from nltk.corpus import stopwords


def _load_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


# Negations are kept: dropping them made "is safe" and "is not safe" the same
# input. Contractions are expanded first ("doesn't" -> "does not"), because the
# letters-only filter would otherwise split them into "doesn" + "t".
# Many fake articles lost their apostrophes when the datasets were scraped
# ("don t": 3.9 per 1,000 words in Fake.csv, 0.3 in True.csv), so the stripped
# form is expanded too; otherwise "not" would survive mainly in real articles
# and become a marker of the source instead of a negation.
NEGATIONS = {"no", "nor", "not", "never"}
STOP_WORDS = _load_stopwords() - NEGATIONS
_APOSTROPHE = r"(?:[’']| )"  # "don't", "don’t" or the stripped "don t"
CONTRACTIONS = [
    (re.compile(rf"\bwon{_APOSTROPHE}t\b"), "will not"),
    (re.compile(rf"\bcan{_APOSTROPHE}t\b"), "can not"),
    (re.compile(rf"\bshan{_APOSTROPHE}t\b"), "shall not"),
    (re.compile(rf"\bain{_APOSTROPHE}t\b"), "not"),
    (re.compile(r"\b(do|does|did|is|are|was|were|has|have|had|could|would|should"
                r"|must|need|might)n(?:[’']| )t\b"), r"\1 not"),
    (re.compile(r"n[’']t\b"), " not"),
]

# Leading wire-service dateline, e.g. "WASHINGTON (Reuters) - ",
# "SEOUL/BEIJING (Reuters) - " or "GADSDEN, Ala. (Reuters) - ". Nearly every
# article in True.csv starts with one, so leaving it in lets models classify by
# source tag instead of content. The place is up to six capitalised words plus
# an optional ", state/date" part, so an ordinary sentence such as "The report
# (Reuters) said ..." is not cut (the word "Reuters" is still removed below).
_PLACE_WORD = r"[A-Z0-9][\w.'’/&-]*"
REUTERS_DATELINE = re.compile(
    rf"^\s*(?:{_PLACE_WORD}(?:\s+{_PLACE_WORD}){{0,5}})?(?:,[^\n()]{{0,60}}?)?"
    r"\s*\((?i:\s*reuters\s*)\)\s*[-–—]*\s*"
)
# The end of an attribution such as "Via: Daily Mail" or "Source: Washington
# Post". The datasets lost their line breaks, so the name usually runs straight
# into the next sentence ("Washington PostTo be fair"): it ends at that glue
# point (lower case followed by upper case), a parenthesis, a period or a line
# break. If none comes within the limit, only the marker itself is removed, so
# "Source: the ministry reported 4,000 new cases on Monday" keeps its content.
_ATTRIBUTION_END = r"(?=(?<=[a-z0-9])[A-Z]|[\n.()]|\Z)"


# Start of a marker: a word boundary, or a glue point as in "pjmediaRead more:".
_MARKER_START = r"(?:\b|(?<=[a-z])(?=[A-Z]))"


def _attribution(limit):
    return rf"(?:[^\n.()]{{0,{limit}}}?{_ATTRIBUTION_END})?"


# Publishing boilerplate that identifies the source site rather than the
# content. In this dataset each pattern occurs almost only in one class (e.g.
# "Featured image via" in 35% of fake and 0% of real articles; "Reuters" in
# 99.8% of real articles), so models would learn the source, not the story.
# Keywords are case-insensitive via (?i:...); where a credit must be followed
# by a name, [A-Z] is case-sensitive so ordinary prose ("the photo by the
# witness") is left alone.
BOILERPLATE_PATTERNS = [
    # Image credits: "Featured image via Getty Images", "Photo by X", ...
    r"(?i:featured\s+image\b)[^\n.]{0,120}",  # no leading \b: often glued, "videoFeatured image"
    r"(?i:(?:image|photo|picture)\s+(?:via|credit|courtesy)\b)[^\n.]{0,80}",
    # "Photo by Chip Somodevilla / Getty Images": up to four capitalised words
    # on each side of an optional slash, not the rest of the sentence.
    r"(?i:\b(?:image|photo|picture)\s+by)\s*:?\s*[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,3}"
    r"(?:\s*/\s*[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*){0,3})?",
    r"(?i:\bgetty\s+images\b)",
    r"(?i:\bscreen\s*(?:shot|capture|grab)s?\b)",
    r"(?i:\b(?:wikimedia(?:\s+commons)?|flickr)\b)",
    # Source attributions: "Via: NYP", "Read more: pjmedia", "21st Century Wire"
    _MARKER_START + r"(?i:via\s*:)" + _attribution(40),
    _MARKER_START + r"(?i:read\s+more\s*:)" + _attribution(40),
    r"(?i:\b21st\s+century\s+wire\b)",
    # Embedded tweets: "- Name (@handle) December 1, 2016", pic links, @handles
    r"\(@\w+\)\s+[A-Za-z]+\s+\d{1,2},\s+\d{4}",
    r"(?i:\bpic\.twitter\.com/)\S*",
    r"@\w+",
    # Wire-service credits ("Reporting by Jane Doe; Editing by ...") and name
    r"(?i:\b(?:additional\s+)?(?:reporting|editing|writing)\s+by)\s+[A-Z][^\n.;)]{0,80}",
    r"(?i:\breuters\b)",
    # --- WELFake sources (found by scanning its non-ISOT articles) ---
    # Real side: NYT briefing furniture, credit lines, author footers, and the
    # outlet name Breitbart (labelled "real" in WELFake).
    r"(?i:\(want\s+to\s+get\s+this\s+briefing\s+by\s+email\?)[^)\n]{0,80}\)?",
    r"(?i:good\s+morning\.\s+here\S{0,3}s\s+what\s+you\s+need\s+to\s+know)[^\n.:]{0,40}:?",
    r"(?:[A-Z][\w'’-]*\.?\s+(?:and\s+)?){1,8}(?i:contributed\s+(?:reporting|research|to\s+this\s+report))[^\n.]{0,60}",
    r"(?i:\bfollow\s+(?:us|him|her|me|[a-z][\w.'-]*(?:\s+[a-z][\w.'-]*){0,3})\s+on\s+(?:twitter|facebook|instagram))[^\n.]{0,60}",
    r"(?:[A-Z][a-z]+\s+){1,3}on\s+Twitter[^\n]{0,40}\s*$",  # "Pam Key on Twitter @x" footer
    r"\b[\w.+-]+@[\w-]+\.[\w.]+",                          # e-mail addresses
    r"(?i:\bat\s+[\w-]+\s*\.\s*(?:com|org|net)\b)",       # "at briefing . com"
    r"(?i:\bbreitbart(?:\s+news)?\b)",
    # Fake side: share buttons, site navigation, republishing notes, appeals.
    r"(?i:this\s+(?:post|article)\s+(?:was\s+)?(?:originally\s+)?(?:published|appeared)\s+(?:on|at|in|by))[^\n.]{0,80}",
    r"(?i:\bget\s+short\s+url\b)",
    r"(?i:\bshare\s+on\s+(?:facebook|twitter|google\+?|linkedin|reddit|pinterest|whatsapp|email)\b)",
    r"(?i:\bshare\s+this(?:\s+(?:article|story|post))?\s*[:!]?)",
    r"(?i:\byou\s+are\s+here\s*:\s*home\b)",
    r"(?i:\bnext\s+prev\s+swipe\s+left\s*/\s*right\b)",
    r"(?i:\bwe\s+are\s+change\b)",
    r"(?i:\bdonate\s*!)",
    r"(?i:\bentire\s+article\s+click\s+link\b)",
    # "Click here to/for ..." prompts; "users who click here and there" stays.
    r"(?i:\bclick\s+here\b)(?:\s+(?i:to|for)\b" + _attribution(50) + ")?",
    _MARKER_START + r"(?i:source\s*:)" + _attribution(40),
    r"(?i:\bemail\s+newsletter\s*:)",
    r"(?i:\b(?:sign\s+up\s+for|subscribe\s+to)\s+(?:our|the)\s+(?:free\s+)?(?:e-?mail\s+)?newsletter\b)[^\n.]{0,40}",
    r"(?i:\brelated\s*:)",
    r"(?i:\bposted\s+(?:on|at))\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}",
    r"(?i:\bposts?\s+by)\s+[A-Z][^\n.]{0,40}",
    r"(?i:\bcopyright\b|\ball\s+rights\s+reserved\b)",
]
BOILERPLATE = re.compile("|".join(BOILERPLATE_PATTERNS))
URL_PATTERN = re.compile(r"http\S+|www\.\S+")
NON_LETTERS = re.compile(r"[^a-z\s]")


# Other leading datelines/stamps: "WASHINGTON — ", "RIO DE JANEIRO — " (NYT
# style; the dash is often mis-decoded as U+FFFD) and "Wed, 26 Oct 2016".
OTHER_DATELINE = re.compile(
    r"^\s*(?:[A-Z][A-Z .,'’/-]{1,40}?\s*[—–�]\s*"
    r"|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,?\s+\d{1,2}\s+"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})"
)


def strip_dateline(text):
    text = REUTERS_DATELINE.sub("", text, count=1)
    return OTHER_DATELINE.sub("", text, count=1)


def strip_boilerplate(text):
    return BOILERPLATE.sub(" ", text)


WHITESPACE = re.compile(r"\s+")


def prepare_transformer_text(text):
    """Light cleaning for the transformer model: the same dateline, boilerplate
    and URL removal as clean_text, but case, punctuation and stopwords are
    kept, because a transformer reads whole sentences."""
    text = strip_dateline(text)
    text = strip_boilerplate(text)
    text = URL_PATTERN.sub("", text)
    return WHITESPACE.sub(" ", text).strip()


def expand_negations(text):
    for pattern, replacement in CONTRACTIONS:
        text = pattern.sub(replacement, text)
    return text


def clean_text(text):
    text = strip_dateline(text)
    text = strip_boilerplate(text)
    text = expand_negations(text.lower())
    text = URL_PATTERN.sub("", text)
    text = NON_LETTERS.sub(" ", text)

    words = [word for word in text.split() if word not in STOP_WORDS]

    return " ".join(words)
