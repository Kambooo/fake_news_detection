import pytest

from app.services.preprocessing import clean_text, strip_boilerplate, strip_dateline


@pytest.mark.parametrize(
    "raw, expected_start",
    [
        ("WASHINGTON (Reuters) - The Senate voted.", "The Senate voted."),
        ("SEOUL/BEIJING (Reuters) - Talks resumed.", "Talks resumed."),
        ("RIO DE JANEIRO \u2014 The Games began.", "The Games began."),
        ("WASHINGTON \ufffd President Trump said.", "President Trump said."),
        ("Wed, 26 Oct 2016 The FBI announced.", "The FBI announced."),
        ("GADSDEN, Ala. (Reuters) - Voters met.", "Voters met."),
        ("San Diego (Reuters) - Prices rose.", "Prices rose."),
        ("WASHINGTON, March 9 (Reuters) - The court ruled.", "The court ruled."),
    ],
)
def test_strip_dateline(raw, expected_start):
    assert strip_dateline(raw).strip() == expected_start


def test_dateline_only_stripped_at_start():
    # The dateline prefix is capped at 120 characters, so a tag deep in the
    # article body is left alone.
    text = "The council met today and voted on the budget. " * 3 + "WASHINGTON (Reuters) - tag."
    assert strip_dateline(text) == text


def test_dateline_needs_a_place_name():
    text = "The report (Reuters) said the bill passed."
    assert strip_dateline(text) == text


@pytest.mark.parametrize(
    "boilerplate",
    [
        "Featured image via Getty Images",
        "Via: NYP",
        "Read more: pjmedia",
        "pic.twitter.com/abc123",
        "@SomeHandle",
        "(Reporting by Jane Doe; Editing by John Smith)",
        "Share on Facebook Share on Twitter",
        "This post was originally published on Example News",
        "Follow Pam Key on Twitter",
        "Breitbart News",
        "Source: Washington Post",
        "Read more: pjmediaRead more: pjmedia",
        "Click here to see the full story",
        "Photo by Chip Somodevilla / Getty Images",
    ],
)
def test_boilerplate_removed(boilerplate):
    cleaned = clean_text(f"The council met today. {boilerplate}")
    assert cleaned == clean_text("The council met today.")


@pytest.mark.parametrize(
    "prose",
    [
        "Police said the photo by the witness was key.",
        "Many groups contributed to this report on climate.",
        "The reporting by the paper was wrong.",
    ],
)
def test_ordinary_prose_kept(prose):
    assert strip_boilerplate(prose) == prose


@pytest.mark.parametrize(
    "text, kept",
    [
        # an attribution ends where the glued-on next sentence starts
        ("Source: Washington PostTo be fair, the plan failed.", "To be fair, the plan failed."),
        # with no end of the attribution in sight, only the marker goes
        ("Source: the ministry reported 4,000 new cases on Monday.", "the ministry reported 4,000 new cases on Monday."),
        ("Users who click here and there are tracked.", "and there are tracked."),
        ("A photo by Jane Doe won the prize.", "won the prize."),
    ],
)
def test_markers_do_not_swallow_content(text, kept):
    assert strip_boilerplate(text).strip().endswith(kept)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("The vaccine is not dangerous.", "vaccine not dangerous"),
        ("It doesn't work and won't, can't or shan't.", "not work not not shall not"),
        ("It never worked; no one knew, nor cared.", "never worked no one knew nor cared"),
        ("He didn\u2019t say.", "not say"),
        # apostrophes stripped by the scraper, common in the fake articles
        ("They just don t know and he isn t sure, it won t pass", "not know not sure not pass"),
        ("Clinton t-shirts and Lincoln T. Smith", "clinton shirts lincoln smith"),
    ],
)
def test_clean_text_keeps_negations(text, expected):
    assert clean_text(text) == expected


def test_negation_changes_the_input():
    assert clean_text("The vaccine is safe.") != clean_text("The vaccine is not safe.")


def test_reuters_word_removed_anywhere():
    assert "reuters" not in clean_text("A source told Reuters on Monday.")


def test_clean_text_normalises():
    assert clean_text("The U.S. economy GREW 3%! See https://x.com/a") == "u economy grew see"


def test_clean_text_empty_for_noise():
    assert clean_text("!!! 123 ??? ...") == ""


def test_transformer_text_keeps_sentences_but_drops_source_markers():
    from app.services.preprocessing import prepare_transformer_text

    raw = (
        "WASHINGTON (Reuters) - The Senate, on Tuesday, voted 52-48.\n\n"
        "Read more at https://example.com/story  Featured image via Getty Images"
    )
    text = prepare_transformer_text(raw)
    assert text.startswith("The Senate, on Tuesday, voted 52-48.")  # case, punctuation, digits kept
    assert "Reuters" not in text and "http" not in text and "Getty" not in text
    assert "  " not in text and "\n" not in text
