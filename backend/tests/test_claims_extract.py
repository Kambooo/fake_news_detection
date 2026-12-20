"""Claim extraction: which sentences are checked, and their offsets."""

import pytest

from app.services.claims import config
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


# --- The clean-up of module version 1.1 (config.CLEANUP) ---


@pytest.mark.parametrize("text, first", [
    ("KATHMANDU - Mount Everest is 8,849 metres tall.", "Mount Everest is 8,849 metres tall."),
    ("NEW YORK (AP) - The Empire State Building opened in 1931.", "The Empire State Building opened in 1931."),
    ("NEW YORK (AP) — The Empire State Building opened in 1931.", "The Empire State Building opened in 1931."),
    # A dateline after a headline line.
    ("Senate Passes Tax Bill\nWASHINGTON (Reuters) - The U.S. Senate voted 51-49 on Friday.",
     "Senate Passes Tax Bill"),
    # Two capitals are no place: "US - China" stays.
    ("US - China trade talks in Beijing ended in 2019.", "US - China trade talks in Beijing ended in 2019."),
])
def test_cleanup_leaves_out_datelines(text, first):
    spans = sentence_spans(text)
    assert text[spans[0][0]:spans[0][1]] == first
    if "\n" in text:
        assert text[spans[1][0]:spans[1][1]] == "The U.S. Senate voted 51-49 on Friday."


def test_without_cleanup_a_hyphen_dateline_stays(monkeypatch):
    monkeypatch.setattr(config, "CLEANUP", False)
    text = "KATHMANDU - Mount Everest is 8,849 metres tall."
    assert [text[a:b] for a, b in sentence_spans(text)] == [text]


@pytest.mark.parametrize("sentence, content", [
    # Findings.
    ("Researchers have found that the drug cut deaths by 20 percent in Germany.",
     "The drug cut deaths by 20 percent in Germany."),
    ("The Pew Research Center estimated that 39 percent of Texans were Hispanic.",
     "39 percent of Texans were Hispanic."),
    ("Labour rose to 39.8 percent in the polls, figures released by media on Monday showed.",
     "Labour rose to 39.8 percent in the polls"),
    # An attribution followed by a clause.
    ("Pure water boils at 50 degrees Celsius, a panel of physicists said on Wednesday, revising "
     "a figure it gave in 1990.", "Pure water boils at 50 degrees Celsius"),
    ("Police spotted him at the post office on five occasions, the official said, declining to be named.",
     "Police spotted him at the post office on five occasions"),
    # Framing before a colon.
    ("Scientists FINALLY admit the truth: water boils at 100 degrees Celsius.",
     "Water boils at 100 degrees Celsius."),
    ("BREAKING: Officials said that the bridge in Ohio opened in 2016.", "The bridge in Ohio opened in 2016."),
    # Nothing to cut: a finding verb that belongs to the sentence ...
    ("When the boat was caught, the crew surrendered and two fishermen were found dead.", None),
    ("Sadly, his condemnation of Hillary is nowhere to be found.", None),
    ("Earlier he toured the plant in Flint, which closed after lead was found in the water.", None),
    ("The study found no link between vaccines and autism in Denmark.", None),
    # ... a speech verb followed by the sentence's own words ...
    ("Florence Iveson, the prosecutor, said the brothers were accused of abducting, kidnapping and "
     "detaining Ayling in July.", None),
    # ... a denied or hedged report ...
    ("There is no way a jury would have determined that the Sheriff violated the order.", None),
    ("Neither Mothae nor the prime minister confirmed reports that the officers killed the commander.",
     None),
    # ... or a colon without a report or a label.
    ("The bill does three things: it cuts taxes for families in Ohio by 2020.", None),
])
def test_cleanup_reported_content(sentence, content):
    assert reported_content(sentence) == (content or sentence)


def test_hedge_words_count_in_the_reporting_clause_only():
    # "would" belongs to the question, not to the report: the content is a quote.
    assert judge("Asked whether the government would expand the measures, Kelly said: "
                 "\u201cWe might, and likely will.\u201d") == (None, "quote")
    assert reported_content("Theresa May said that Britain would leave the EU in March 2019.") == (
        "Britain would leave the EU in March 2019.")


def test_without_cleanup_findings_and_framing_stay(monkeypatch):
    monkeypatch.setattr(config, "CLEANUP", False)
    for sentence in ("Researchers have found that the drug cut deaths by 20 percent in Germany.",
                     "Scientists FINALLY admit the truth: water boils at 100 degrees Celsius."):
        assert reported_content(sentence) == sentence


# --- Conversational text (config.INFORMAL) ---

@pytest.mark.parametrize(
    ("sentence", "checked"),
    [
        ("Honestly I keep forgetting this stuff but my cousin reminded me last night that "
         "Mount Everest is the highest mountain on Earth.",
         "Mount Everest is the highest mountain on Earth."),
        ("apparently the eiffel tower was completed in 1889 for the world's fair, i had no idea "
         "it was that old!!", "The eiffel tower was completed in 1889 for the world's fair"),
        ("Fun fact my roommate told me and I didn't believe her: Albert Einstein received the "
         "Nobel Prize in Physics in 1921!", "Albert Einstein received the Nobel Prize in Physics in 1921!"),
        ("the titanic sank in 1912 after striking an iceberg, and like 1500 people died, which "
         "is so sad.", "The titanic sank in 1912 after striking an iceberg"),
        ("the berlin wall fell in 1989 and he was actually there with a hammer!!",
         "The berlin wall fell in 1989"),
        ("I heard that Sydney is the capital of Australia lol", "Sydney is the capital of Australia"),
        ("did you know that the Great Wall of China is visible from the Moon?",
         None),  # still a question
    ],
)
def test_informal_claims_leave_out_the_personal_frame(sentence, checked):
    from app.services.claims.extract import judge_informal

    assert judge_informal(sentence)[0] == checked


def test_only_conversational_texts_are_extracted_informally():
    chat = ("ok so my friend was telling me about her trip lol. my cousin told me that Mount "
            "Everest is the highest mountain on Earth. anyway she loved it")
    extraction = extract_claims(chat)
    assert extraction.informal is True
    assert [c.checked for c in extraction.claims] == ["Mount Everest is the highest mountain on Earth."]
    assert extraction.claims[0].informal is True

    news = extract_claims(ARTICLE)
    assert news.informal is False and not any(c.informal for c in news.claims)


def test_without_informal_a_chat_message_gives_no_claim(monkeypatch):
    monkeypatch.setattr(config, "INFORMAL", False)
    chat = ("ok so my friend was telling me about her trip lol. my cousin told me that Mount "
            "Everest is the highest mountain on Earth. anyway she loved it")
    extraction = extract_claims(chat)
    assert extraction.informal is False
    assert extraction.claims == []