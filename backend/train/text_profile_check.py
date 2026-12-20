"""How often does services.text_profile call a news article "conversational"?

Run from backend/: python -m train.text_profile_check  (~20 min, most of it
loading the data) -> ml_models/text_profile_check.json

The detector is meant for personal, chat-like input, where the style models'
verdict does not apply. On the test splits of ISOT and WELFake, which are news
articles, it should rarely fire; the shares are given per test set and label,
because fake news is often written informally too. It runs on the lightly
cleaned text the transformer models see (case and punctuation kept).
"""

import json
from collections import Counter
from datetime import UTC, datetime

from app.services import text_profile
from train.common import FAKE_LABEL, MODELS_DIR, load_training_data, split_dataset

OUT_PATH = MODELS_DIR / "text_profile_check.json"


def check(df):
    _, X_test, _, y_test = split_dataset(df)
    texts = df.loc[X_test.index, "transformer_text"]
    result = {}
    for label, name in ((FAKE_LABEL, "FAKE"), (1 - FAKE_LABEL, "REAL")):
        subset = texts[y_test == label]
        profiles = [text_profile.profile(t) for t in subset]
        flagged = sum(p["kind"] == "conversational" for p in profiles)
        signals = Counter(s for p in profiles for s in p["signals"])
        result[name] = {
            "articles": len(profiles),
            "conversational": flagged,
            "share": round(flagged / len(profiles), 4) if profiles else None,
            "signal_counts": dict(sorted(signals.items())),
        }
    return result


def main():
    data = load_training_data()
    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Share of test-split news articles that services/text_profile.py calls "
                "conversational (its signals: first_person, personal_relations, chat_words, lowercase_starts; "
                f"at least {text_profile.MIN_SIGNALS} needed). Input: transformer_text.",
        "settings": {"opening_words": text_profile.OPENING_WORDS,
                     "min_signals": text_profile.MIN_SIGNALS,
                     "chat_words": len(text_profile.CHAT_WORDS)},
        "test_sets": {name: check(df) for name, df in data.items() if df is not None},
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test_sets"], indent=2))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
