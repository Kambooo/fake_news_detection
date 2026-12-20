"""External (non-ISOT) data: WELFake minus every article that also appears in ISOT.

WELFake (Verma et al., 2021; CC BY 4.0) merges Kaggle, McIntire, Reuters and
BuzzFeed Political articles. Its Reuters part is ISOT, so overlapping articles
(same cleaned text or same normalised title) are removed; what remains comes
from other sources.

Note: WELFake's documentation says label 0 = fake, but checked against the
~44k articles it shares with ISOT, 1 = fake and 0 = real (as in this project).
"""

import re

import pandas as pd

from app.services.preprocessing import clean_text, prepare_transformer_text
from train.common import DATA_DIR, FAKE_LABEL, REAL_LABEL

WELFAKE_PATH = DATA_DIR / "external" / "WELFake_Dataset.csv"


def external_available():
    return WELFAKE_PATH.exists()


def _normalise_title(title):
    return re.sub(r"[^a-z0-9]+", " ", str(title).lower()).strip()


def load_external(isot_raw):
    """WELFake minus anything that also appears in ISOT."""
    if not WELFAKE_PATH.exists():
        raise SystemExit(
            f"{WELFAKE_PATH} not found. Run: python -m data.download_welfake"
        )

    df = pd.read_csv(WELFAKE_PATH)
    stats = {"raw_articles": int(len(df))}

    df = df.dropna(subset=["text"]).copy()
    df["label"] = df["label"].astype(int)
    raw = df["text"].astype(str)
    df["text"] = raw.apply(clean_text)
    df["transformer_text"] = raw.apply(prepare_transformer_text)
    df = df[df["text"].str.strip() != ""]
    stats["after_empty_removed"] = int(len(df))

    isot_texts = set(isot_raw["text"])
    isot_titles = set(isot_raw["title_norm"]) - {""}
    df["title_norm"] = df["title"].fillna("").apply(_normalise_title)
    in_isot = df["text"].isin(isot_texts) | df["title_norm"].isin(isot_titles)
    stats["isot_overlap_removed"] = int(in_isot.sum())
    df = df[~in_isot]

    label_counts = df.groupby("text")["label"].nunique()
    conflicting = label_counts[label_counts > 1].index
    df = df[~df["text"].isin(conflicting)]
    stats["conflicting_dropped"] = int(len(conflicting))

    before = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    stats["duplicates_dropped"] = int(before - len(df))

    stats.update({
        "unique_articles": int(len(df)),
        "fake_articles": int((df["label"] == FAKE_LABEL).sum()),
        "real_articles": int((df["label"] == REAL_LABEL).sum()),
    })
    print("External set:", stats)
    # The title is not a model input; significance.py uses it to find test
    # articles whose title also occurs in the training split.
    return df[["title", "text", "transformer_text", "label"]], stats


def isot_reference():
    """Cleaned ISOT texts and normalised titles, for overlap removal."""
    from train.common import _isot_cleaned

    raw = _isot_cleaned()
    return pd.DataFrame({
        "text": raw["text"],
        "title_norm": raw["title"].fillna("").apply(_normalise_title),
    })
