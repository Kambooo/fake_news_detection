"""Claim extraction: which sentences are checked, and their offsets."""

import pytest

from app.services.claims.extract import (
    extract_claims,
    judge,
    reported_content,
    sentence_spans,
    signals,
)

ARTICLE = (
    "WASHINGTON (Reuters) - The U.S. Senate voted 51-49 on Jan. 5 to approve the "
    "tax bill, officials said. He said it was a great day.\n"
    "Senate Passes Tax Bill\n"
    "The bill cuts the corporate tax rate to 21 percent from 35 percent, according "
    "to the Joint Committee on Taxation. I think the Democrats should be ashamed. "
    "Will the House pass it before Christmas? “This is a disgrace,” said Senator "
    "Chuck Schumer. Featured image via Getty Images and Chip Somodevilla."
)


def test_offsets_point_into_the_original_text():
    extraction = extract_claims(ARTICLE)
    assert extraction.claims
    for claim in extraction.claims:
        assert ARTICLE[claim.start:claim.end] == claim.text


def test_keeps_factual_sentences_and_skips_the_rest():
    extraction = extract_claims(ARTICLE)
    assert [c.text for c in extraction.claims] == [
        "The U.S. Senate voted 51-49 on Jan. 5 to approve the tax bill, officials said.",
        "The bill cuts the corporate tax rate to 21 percent from 35 percent, according "
        "to the Joint Committee on Taxation.",
    ]
    # The dateline is not part of the first claim.
    assert extraction.claims[0].start == ARTICLE.index("The U.S. Senate")
    assert extraction.sentences == 8
    assert extraction.candidates == 2
    assert extraction.skipped == {
        "boilerplate": 1, "opinion": 1, "question": 1, "quote": 1, "pronoun": 1,
        "too_short": 1,
    }


def test_reported_speech_is_checked_as_its_content():
    claims = extract_claims(ARTICLE).claims
    assert claims[0].checked == "The U.S. Senate voted 51-49 on Jan. 5 to approve the tax bill"
    assert claims[1].checked == "The bill cuts the corporate tax rate to 21 percent from 35 percent"


@pytest.mark.parametrize("sentence, content", [
    ("The World Bank said on Tuesday that Brazil's economy shrank 3.8% in 2015.",
     "Brazil's economy shrank 3.8% in 2015."),
    ("Officials told reporters that the bridge in Minneapolis collapsed in 2007.",
     "The bridge in Minneapolis collapsed in 2007."),
    ("The minister told the BBC: Turnout reached 72 percent in 2019.",
     "Turnout reached 72 percent in 2019."),
    ("The economy grew 3.8% in 2015, the ministry said in a statement.",
     "The economy grew 3.8% in 2015"),
    # Not reported speech: "that" starts a relative clause, so nothing is cut.
    ("The report said the company that made the cars was fined $5 million.",
     "The report said the company that made the cars was fined $5 million."),
])
def test_reported_content(sentence, content):
    assert reported_content(sentence) == content


@pytest.mark.parametrize("sentence, reason", [
    ("He said the attack killed 12 people in Paris.", "pronoun"),
    ("But they said that Hillary Clinton deleted 33,000 emails in 2014.", None),
    ("The ministry said that it would hire 3,000 new teachers in 2017.", "pronoun"),
    ("This was the largest protest in the history of Washington.", "pronoun"),
    ("I was in Paris when the bomb exploded in November 2015.", "first_person"),
    ("In my opinion the Senate made a terrible mistake in 2017.", "opinion"),
    ("Congress ought to repeal the 2010 health care law immediately.", "opinion"),
    ("Is Barack Obama really born in Kenya in 1961?", "question"),
    ("“We will rebuild the whole city,” the mayor said on Monday.", "quote"),
    ("Prices went up a lot and people are very unhappy about it.", "no_signal"),
    ("Paris is nice.", "too_short"),
    ("Featured image via Getty Images and Chip Somodevilla.", "boilerplate"),
    (" ".join(["word"] * 61) + " in 2016.", "too_long"),
])
def test_skip_reasons(sentence, reason):
    checked, found = judge(sentence)
    if reason is None:
        assert checked is not None
    else:
        assert checked is None and found == reason


def test_world_war_i_is_not_first_person():
    checked, found = judge("World War I ended in November 1918 with an armistice.")
    assert checked == "World War I ended in November 1918 with an armistice."
    assert found == ("name", "date")


def test_told_reuters_keeps_the_word():
    sentence = "The minister told Reuters the plan would cost $3 billion over ten years."
    claim = extract_claims(sentence).claims[0]
    assert claim.text == claim.checked == sentence


def test_signals():
    assert signals("Paris is the capital of Germany") == ("name",)
    assert signals("The economy grew 3.8% last year") == ("number",)
    assert signals("The law took effect in 2014") == ("date",)  # a year is a date, not a number
    assert signals("the meeting is on Tuesday") == ()
    assert signals("Theresa May met Angela Merkel on May 5") == ("name", "number", "date")


def test_keeps_at_most_max_claims_preferring_more_signals():
    sentences = [f"Officials in Ohio opened bridge number {i} to traffic." for i in range(5)]
    sentences.insert(3, "Barack Obama visited Ohio on March 4, 2016 with 300 staff.")
    text = " ".join(sentences)
    extraction = extract_claims(text, max_claims=3)
    assert extraction.candidates == 6
    # The three-signal sentence is kept although it comes fourth; text order is kept.
    assert [c.text for c in extraction.claims] == [sentences[0], sentences[1], sentences[3]]


def test_repeated_sentences_are_checked_once():
    sentence = "The Senate passed the bill by 51 votes to 49 in December 2017."
    extraction = extract_claims(f"{sentence}\n{sentence}")
    assert len(extraction.claims) == 1
    assert extraction.skipped == {"repeated": 1}


def test_titles_before_a_name_do_not_end_a_sentence():
    # Punkt's English model alone splits after "Gov." and "Atty."; Sen. and Gen. it knows.
    text = (
        "Among the frontrunners are Indiana Gov. Mike Pence and New Jersey Gov. Chris Christie. "
        "Atty. Gen. Jeff Sessions met Sen. Ted Cruz in March 2017."
    )
    assert [text[a:b] for a, b in sentence_spans(text)] == [
        "Among the frontrunners are Indiana Gov. Mike Pence and New Jersey Gov. Chris Christie.",
        "Atty. Gen. Jeff Sessions met Sen. Ted Cruz in March 2017.",
    ]


def test_headline_without_full_stop_is_its_own_sentence():
    text = "Trump Signs Order On Steel Tariffs In 2018\nThe order raises tariffs on steel to 25 percent."
    extraction = extract_claims(text)
    assert [c.text for c in extraction.claims] == [
        "Trump Signs Order On Steel Tariffs In 2018",
        "The order raises tariffs on steel to 25 percent.",
    ]
