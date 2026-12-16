"""LIAR (Wang, 2017): 12,836 short statements rated by PolitiFact.

Download it first: python -m data.download_liar (data/external/liar/,
git-ignored; research use only, see the script).

Each item is one statement, usually one sentence, with one of six PolitiFact
ratings. The rating is a fact-checker's verdict on the claim, not a label for
its publisher, so LIAR asks the style models something they were not trained
for. Nothing is trained on LIAR: its train, valid and test files are used
together as one test set.

Binary mappings (FAKE = 1, REAL = 0, as in the rest of the project):
    five_labels  FAKE = pants-fire, false, barely-true; REAL = mostly-true, true;
                 half-true left out (the main result)
    six_labels   the same with half-true counted as REAL (the common 3/3 split)

Cleaning follows the articles': clean_text, then empty statements, statements
whose cleaned text has more than one rating, and repeats are dropped. Given
the served models' training texts, load_liar also drops the statements that
occur in them: the same cleaned text, or the whole cleaned statement (at least
MIN_CONTAINED_TOKENS words) word for word inside a cleaned training article.
"""

import csv
import re

import numpy as np
import pandas as pd

from app.services.preprocessing import clean_text, prepare_transformer_text
from train.common import DATA_DIR, FAKE_LABEL, REAL_LABEL

LIAR_DIR = DATA_DIR / "external" / "liar"
SPLITS = ("train", "valid", "test")
COLUMNS = (
    "id", "rating", "statement", "subjects", "speaker", "speaker_job", "state", "party",
    "barely_true_count", "false_count", "half_true_count", "mostly_true_count",
    "pants_on_fire_count", "context",
)
# PolitiFact's ratings, most truthful first.
RATINGS = ("true", "mostly-true", "half-true", "barely-true", "false", "pants-fire")
FAKE_RATINGS = ("barely-true", "false", "pants-fire")
MAPPINGS = {
    "five_labels": {"FAKE": FAKE_RATINGS, "REAL": ("true", "mostly-true")},
    "six_labels": {"FAKE": FAKE_RATINGS, "REAL": ("true", "mostly-true", "half-true")},
}
LEFT_OUT = -1  # binary_labels() for a rating the mapping leaves out
MIN_CONTAINED_TOKENS = 6

SAYS_PREFIX = re.compile(r"^says,?\s+(?:that\s+)?", re.IGNORECASE)


def liar_available(directory=LIAR_DIR):
    return all((directory / f"{split}.tsv").exists() for split in SPLITS)


def read_liar(directory=LIAR_DIR):
    """The three TSV files as one frame: id, rating, statement, split.
    Statements contain double quotes, so quote handling is off."""
    if not liar_available(directory):
        raise SystemExit(f"LIAR not found in {directory}. Run: python -m data.download_liar")
    frames = []
    for split in SPLITS:
        df = pd.read_csv(
            directory / f"{split}.tsv", sep="\t", header=None, names=COLUMNS,
            quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False, encoding="utf-8",
        )
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    unknown = set(df["rating"]) - set(RATINGS)
    if unknown:
        raise ValueError(f"unknown LIAR ratings: {sorted(unknown)}")
    return df[["id", "rating", "statement", "split"]]


def binary_labels(ratings, mapping):
    """FAKE_LABEL / REAL_LABEL for each rating under one of MAPPINGS, and
    LEFT_OUT for a rating the mapping leaves out."""
    sides = MAPPINGS[mapping]
    lookup = {r: FAKE_LABEL for r in sides["FAKE"]} | {r: REAL_LABEL for r in sides["REAL"]}
    return np.array([lookup.get(r, LEFT_OUT) for r in ratings], dtype=int)


def contained_in(statements, articles, min_tokens=MIN_CONTAINED_TOKENS):
    """For each cleaned statement, whether it occurs word for word inside one
    of the cleaned articles. Statements of fewer than min_tokens words are
    never matched this way: too short to tell a quotation from chance."""
    statements = [" ".join(s.split()) for s in statements]
    by_start = {}
    for i, statement in enumerate(statements):
        tokens = statement.split()
        if len(tokens) >= min_tokens:
            by_start.setdefault(tuple(tokens[:min_tokens]), []).append(i)
    found = np.zeros(len(statements), dtype=bool)
    if not by_start:
        return found
    for article in articles:
        tokens = article.split()
        padded = None
        for gram in zip(*(tokens[k:] for k in range(min_tokens))):
            for i in by_start.get(gram, ()):
                if found[i]:
                    continue
                if padded is None:
                    padded = f" {' '.join(tokens)} "
                found[i] = f" {statements[i]} " in padded
    return found


def load_liar(training_texts=None, directory=LIAR_DIR):
    """LIAR cleaned like the articles: without empty, conflicting and repeated
    statements and, if training_texts (cleaned articles) is given, without
    those that occur in it. Statistics in df.attrs["stats"]."""
    df = read_liar(directory)
    stats = {"raw_statements": int(len(df))}
    df["text"] = df["statement"].apply(clean_text)
    df["transformer_text"] = df["statement"].apply(prepare_transformer_text)

    df = df[df["text"].str.strip() != ""]
    stats["empty_dropped"] = stats["raw_statements"] - int(len(df))

    ratings_per_text = df.groupby("text")["rating"].nunique()
    conflicting = df["text"].isin(ratings_per_text[ratings_per_text > 1].index)
    stats["conflicting_dropped"] = int(conflicting.sum())
    df = df[~conflicting]

    before = len(df)
    df = df.drop_duplicates(subset="text")
    stats["duplicates_dropped"] = int(before - len(df))

    if training_texts is not None:
        training_texts = list(training_texts)
        exact = df["text"].isin(set(training_texts)).to_numpy()
        contained = contained_in(df["text"].tolist(), training_texts) & ~exact
        stats["in_training_data"] = {"same_text": int(exact.sum()),
                                     "inside_an_article": int(contained.sum())}
        df = df[~(exact | contained)]

    df = df.reset_index(drop=True)
    stats["statements"] = int(len(df))
    stats["by_rating"] = {r: int((df["rating"] == r).sum()) for r in RATINGS}
    stats["shorter_than_20_characters"] = int((df["statement"].str.strip().str.len() < 20).sum())
    df.attrs["stats"] = stats
    return df


def claim_text(statement):
    """The claim in a statement. PolitiFact writes a paraphrased claim as
    "Says ..." (the speaker says ...); the prefix is dropped and the first
    letter capitalised, so the claim check reads the claim itself."""
    text = SAYS_PREFIX.sub("", statement.strip(), count=1)
    return text[:1].upper() + text[1:]
