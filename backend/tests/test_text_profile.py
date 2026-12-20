"""services/text_profile.py: is the input written like a news article?"""

import pytest

from app.services.text_profile import profile
from tests.conftest import FAKE_STYLE, REAL_STYLE

WIRE = (
    "PARIS (Reuters) - City officials on Tuesday announced a restoration of the Eiffel Tower's "
    "paint. The Eiffel Tower was completed in 1889 for the World's Fair. The work is expected "
    "to take eight months, a spokeswoman said."
)
CASUAL = (
    "ok so my friend was telling me about her paris trip lol. apparently the eiffel tower was "
    "completed in 1889 for the world's fair, i had no idea it was that old!! anyway she said "
    "the view is insane"
)


@pytest.mark.parametrize("text", [WIRE, REAL_STYLE, FAKE_STYLE])
def test_news_and_tabloid_articles_are_news(text):
    # FAKE_STYLE is shouty ("WOW! You won't believe") but not personal
    assert profile(text)["kind"] == "news"


def test_chatty_personal_text_is_conversational():
    assert profile(CASUAL) == {
        "kind": "conversational",
        "signals": ["first_person", "personal_relations", "chat_words", "lowercase_starts"],
    }


@pytest.mark.parametrize(
    ("text", "signals"),
    [
        ("Watched a documentary with my dad yesterday. Neil Armstrong walked on the Moon in 1969.",
         ["first_person", "personal_relations"]),
        ("the berlin wall fell in 1989 haha. grandpa was there with a hammer.",
         ["chat_words", "lowercase_starts"]),
    ],
)
def test_two_signals_are_enough(text, signals):
    assert profile(text) == {"kind": "conversational", "signals": signals}


def test_one_signal_is_not_enough():
    assert profile("Officials said the plan was ready, lol, and the vote is on Monday.") == {
        "kind": "news", "signals": ["chat_words"],
    }


def test_quotations_do_not_count():
    # news quotes people speaking about themselves
    quoted = ('"My sister and I were scared, I could not sleep," the witness told the court. '
              "The trial resumes on Monday.")
    assert profile(quoted) == {"kind": "news", "signals": []}


def test_a_quote_without_quotation_marks_later_in_a_report_does_not_count():
    # the datasets lost many quotation marks: an interviewee's own words appear
    # bare, but only after an impersonal opening
    lede = ("SHANGHAI (Reuters) - Residents of the city's outer districts followed the party "
            "congress on television this week, where delegates approved changes to the "
            "constitution and named new members of the standing committee. Few of them said "
            "they expected the decisions to change daily life in the suburbs soon. ")
    late = "I only watch it if my son is around and he puts it on, she said."
    assert profile(lede + late) == {"kind": "news", "signals": []}


def test_us_is_not_a_chat_word():
    text = ("U.S. officials said the U.S. Navy would send a ship. The U.S. embassy confirmed "
            "the plan. the statement gave no date. the ministry did not comment.")
    assert "chat_words" not in profile(text)["signals"]


def test_empty_text():
    assert profile("") == {"kind": "news", "signals": []}


@pytest.mark.parametrize("path", ["/predict", "/explain"])
def test_prediction_responses_carry_the_profile(client, path):
    body = client.post(path, json={"text": CASUAL, "model": "logistic"}).json()
    assert body["text_profile"]["kind"] == "conversational"
    body = client.post(path, json={"text": WIRE, "model": "logistic"}).json()
    assert body["text_profile"] == {"kind": "news", "signals": []}


def test_compare_carries_the_profile(client):
    body = client.post("/compare", json={"text": CASUAL}).json()
    assert body["text_profile"]["kind"] == "conversational"
