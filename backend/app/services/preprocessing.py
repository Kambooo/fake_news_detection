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
URL_PATTERN = re.compile(r"http\S+|www\.\S+")
NON_LETTERS = re.compile(r"[^a-z\s]")


def strip_dateline(text):
    return REUTERS_DATELINE.sub("", text, count=1)


def clean_text(text):
    text = strip_dateline(text)
    text = text.lower()
    text = URL_PATTERN.sub("", text)
    text = NON_LETTERS.sub(" ", text)

    words = [word for word in text.split() if word not in STOP_WORDS]

    return " ".join(words)
