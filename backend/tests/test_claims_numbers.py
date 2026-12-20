"""The number check (claims/numbers.py) and how verify.py uses it."""

import pytest

from app.services.claims import config
from app.services.claims.numbers import check, claim_values, measurements
from app.services.claims.retrieve import Evidence
from app.services.claims.verify import (
    CONTRADICTED,
    SUPPORTED,
    Thresholds,
    add_number_checks,
    decide,
    score_evidence,
)
from tests.claim_fakes import FakeNli

EVEREST = (
    "Mount Everest is Earth's highest mountain above sea level. Its elevation (snow height) of "
    "8,848.86 m (29,031.7 ft) was most recently established in 2020 by the Chinese and Nepali "
    "authorities."
)
WATER = "Water boils at 100 °C (212 °F) at sea level. The boiling point decreases with altitude."
WALL = ("The Berlin Wall was a guarded concrete barrier that divided Berlin from 1961 to 1989. "
        "The Berlin Wall fell on 9 November 1989, and its demolition began in June 1990.")


@pytest.mark.parametrize("claim, found", [
    ("Mount Everest is 6,120 metres tall", ("6,120 metres", ["8,848.86 m", "29,031.7 ft"])),
    ("Mount Everest is 8,849 metres tall", None),  # within 10 %
    ("Mount Everest is 29,000 feet high", None),  # converted to metres
    ("Mount Everest is 6,120 metres from Kathmandu", None),  # a distance, not its height
])
def test_lengths_of_the_same_property(claim, found):
    result = check(claim, EVEREST, ["Mount Everest"], True)
    assert (result and (result["claim"], result["passage"])) == (found or None)
    if found:
        assert (result["kind"], result["property"]) == ("length", "height")


def test_temperatures_are_converted():
    result = check("Pure water boils at 50 degrees Celsius at sea level", WATER, ["water"], False)
    assert result == {"kind": "temperature", "property": "boiling point",
                      "claim": "50 degrees Celsius", "passage": ["100 °C", "212 °F"]}
    assert check("Water boils at 212 degrees Fahrenheit at sea level", WATER, ["water"], False) is None
    assert check("Water boils at 101 °C at sea level", WATER, ["water"], False) is None  # within 2 °C


def test_years_of_the_same_event():
    result = check("The Berlin Wall fell in 1975", WALL, ["The Berlin Wall"], True)
    assert result == {"kind": "year", "property": "fell", "claim": "1975", "passage": ["1989", "1990"]}
    assert check("The Berlin Wall fell in 1989", WALL, ["The Berlin Wall"], True) is None
    # No event word before the year: "Hawaii in 1961" says nothing of what happened.
    assert claim_values("Barack Obama visited Hawaii in 1961") == []


@pytest.mark.parametrize("passage", [
    # The year of another building's completion.
    "The Eiffel Tower is in Paris. It remained the tallest structure until the Chrysler Building "
    "in New York City was completed in 1930.",
    # Another person, without a name of the subject.
    "His brother was completed in 1968.",
    # The claim's year is in the passage.
    "The Eiffel Tower was completed in 1930 after a renovation that began in 1925.",
])
def test_years_about_something_else_are_not_compared(passage):
    assert check("The Eiffel Tower was completed in 1925", passage, ["The Eiffel Tower"], True) is None


def test_a_passage_must_be_about_the_subject():
    # "It" counts only on a page titled with the claim's names.
    assert check("Mount Everest is 6,120 metres tall", EVEREST.split(". ", 1)[1], ["Mount Everest"],
                 False) is None
    assert check("Mount Everest is 6,120 metres tall", EVEREST, [], True) is None


def test_what_is_not_a_length():
    assert measurements("The basin covers 801,463 km² and cost $5 M.") == []
    assert [v.text for v in measurements("the 8,848-metre peak, 3 km long")] == ["8,848-metre", "3 km"]


CLAIM = "Mount Everest is 6,120 metres tall"


def scored_for(similarity, entailment=0.6):
    evidence = [Evidence("wikipedia", "Mount Everest", "", EVEREST, similarity)]
    nli = FakeNli({(EVEREST, CLAIM): (entailment, 1 - entailment - 0.05, 0.05)})
    return score_evidence(nli, CLAIM, evidence, Thresholds(0.5, 0.7, 0.5))


def test_decide_mode_overrules_the_nli_stance():
    scored = scored_for(0.7)
    assert scored[0].stance == SUPPORTED  # the NLI model reads 6,120 m as fine
    add_number_checks(CLAIM, scored, "decide")
    assert scored[0].number_check["decides"] is True
    assert decide(scored) == (CONTRADICTED, False)


@pytest.mark.parametrize("mode, similarity", [("show", 0.7), ("decide", 0.4)])
def test_shown_only_when_set_so_or_not_relevant(mode, similarity):
    scored = scored_for(similarity)
    add_number_checks(CLAIM, scored, mode)
    assert scored[0].number_check["decides"] is False
    assert scored[0].stance == SUPPORTED


def test_off_adds_nothing(monkeypatch):
    monkeypatch.setattr(config, "NUMBER_CHECK", "off")
    scored = scored_for(0.7)
    add_number_checks(CLAIM, scored)
    assert scored[0].number_check is None
