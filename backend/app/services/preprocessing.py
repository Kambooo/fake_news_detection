import re

import nltk
from nltk.corpus import stopwords


def _load_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


STOP_WORDS = _load_stopwords()

# Leading wire-service dateline, e.g. "WASHINGTON (Reuters) - " or
# "SEOUL/BEIJING (Reuters) - ". Nearly every article in True.csv starts with
# one, so leaving it in lets models classify by source tag instead of content.
REUTERS_DATELINE = re.compile(
    r"^\s*[^\n()]{0,120}?\(\s*reuters\s*\)\s*[-–—]*\s*",
    re.IGNORECASE,
)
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
    r"(?i:\b(?:image|photo|picture)\s+by)\s*:?\s*[A-Z][^\n.]{0,80}",
    r"(?i:\bgetty\s+images\b)",
    r"(?i:\bscreen\s*(?:shot|capture|grab)s?\b)",
    r"(?i:\b(?:wikimedia(?:\s+commons)?|flickr)\b)",
    # Source attributions: "Via: NYP", "Read more: pjmedia", "21st Century Wire"
    r"(?i:\bvia\s*:)\s*[^\n.]{0,40}",
    r"(?i:\bread\s+more\s*:)\s*[^\n.]{0,40}",
    r"(?i:\b21st\s+century\s+wire\b)",
    # Embedded tweets: "- Name (@handle) December 1, 2016", pic links, @handles
    r"\(@\w+\)\s+[A-Za-z]+\s+\d{1,2},\s+\d{4}",
    r"(?i:\bpic\.twitter\.com/)\S*",
    r"@\w+",
    # Wire-service credits ("Reporting by Jane Doe; Editing by ...") and name
    r"(?i:\b(?:additional\s+)?(?:reporting|editing|writing)\s+by)\s+[A-Z][^\n.;)]{0,80}",
    r"(?i:\breuters\b)",
]
BOILERPLATE = re.compile("|".join(BOILERPLATE_PATTERNS))
URL_PATTERN = re.compile(r"http\S+|www\.\S+")
NON_LETTERS = re.compile(r"[^a-z\s]")


def strip_dateline(text):
    return REUTERS_DATELINE.sub("", text, count=1)


def strip_boilerplate(text):
    return BOILERPLATE.sub(" ", text)


def clean_text(text):
    text = strip_dateline(text)
    text = strip_boilerplate(text)
    text = text.lower()
    text = URL_PATTERN.sub("", text)
    text = NON_LETTERS.sub(" ", text)

    words = [word for word in text.split() if word not in STOP_WORDS]

    return " ".join(words)
