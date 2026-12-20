"""Evidence retrieval with the network replaced by httpx.MockTransport."""

import json
import time

import httpx
import pytest

from app.services.claims import config
from app.services.claims.cache import DiskCache, NoCache
from app.services.claims.retrieve import (
    BudgetExceeded,
    Retriever,
    SearchPlan,
    make_client,
    page_to_read,
    page_url,
    query_terms,
    search_plan,
    split_passages,
    title_match,
)
from tests.claim_fakes import FakeEmbedder, mock_client, wikipedia_handler

PAGES = {
    "Germany": (
        "Germany is a country in Central Europe. It lies between the Baltic and "
        "North seas to the north and the Alps to the south. Its capital and largest "
        "city is Berlin, and Germany has about 83 million inhabitants.\n"
        "History\n"
        "The Holy Roman Empire was dissolved in 1806 during the Napoleonic Wars. "
        "Germany was reunified on 3 October 1990, ending the division of the country.\n"
        "See also\n"
        "Germany is also the name of a list of football clubs in this section."
    ),
    "Paris": (
        "Paris is the capital and largest city of France. It has an estimated "
        "population of about 2.1 million residents. Paris is a major centre of "
        "finance, diplomacy, commerce and fashion."
    ),
}
CLAIM = "Paris is the capital of Germany"


@pytest.fixture(autouse=True)
def subject_search(monkeypatch):
    """Most tests here describe the subject search of version 1.1, which is a
    switch, not the served default (config.SEARCH = "terms"); the tests of the
    terms search set it back themselves."""
    monkeypatch.setattr(config, "SEARCH", "subject")


def make_retriever(handler, cache=None, key="", interval=0):
    return Retriever(FakeEmbedder(), client=mock_client(handler), cache=cache or NoCache(),
                     factcheck_key=key, wikipedia_interval=interval)


@pytest.mark.parametrize("claim, terms", [
    ("Paris is the capital of Germany", ["Paris", "Germany"]),
    ("Barack Obama was born in Hawaii in 1961.", ["Barack Obama", "Hawaii", "1961"]),
    ("The U.S. Senate voted 51-49 to approve the tax bill", ["U.S Senate"]),
    ("Officials in Ohio opened the bridge in 2016", ["Officials", "Ohio", "2016"]),
    ("the economy grew 3.8 percent last year", ["economy", "grew", "percent", "last"]),
])
def test_query_terms(claim, terms):
    assert query_terms(claim) == terms


def test_informal_query_terms_do_not_search_a_lone_first_word():
    # chat is often lower case: "The" is not the claim's subject
    assert query_terms("The berlin wall fell in 1989", informal=True) == ["berlin", "wall", "fell", "1989"]
    assert query_terms("The berlin wall fell in 1989") == ["1989"]
    # names written as names are kept
    assert query_terms("The Berlin Wall fell in 1989", informal=True) == ["Berlin Wall", "1989"]


def test_informal_query_terms_follow_the_switch(monkeypatch):
    monkeypatch.setattr(config, "INFORMAL", False)
    assert query_terms("The berlin wall fell in 1989", informal=True) == ["1989"]


@pytest.mark.parametrize("claim, terms, subject", [
    ("Mount Everest is 6,120 metres tall", ("Mount Everest",), "Mount Everest"),
    ("The Berlin Wall fell in 1975", ("Berlin Wall", "1975"), "The Berlin Wall"),
    ("Canberra is the capital of Australia", ("Canberra", "Australia"), "Canberra"),
    ("The Beatles were a rock band from Liverpool", ("Beatles", "Liverpool"), "The Beatles"),
    # A single first word is capitalised anyway: a subject only before is/was/has...
    ("Officials in Ohio opened the bridge in 2016", ("Officials", "Ohio", "2016"), ""),
    ("Pure water boils at 50 degrees Celsius", ("Pure", "Celsius"), ""),
    ("The French government raised taxes in Paris", ("French", "Paris"), ""),
    # The subject must open the claim.
    ("In 2019 Mount Everest was crowded", ("Mount Everest", "2019"), ""),
    ("Climbers say Mount Everest is crowded", ("Climbers", "Mount Everest"), ""),
    # Shouted words are no names; acronyms of up to 4 letters still are.
    ("Scientists FINALLY admit water boils at 100 degrees Celsius", ("Scientists", "Celsius"), ""),
    ("NASA launched the SHOCKING rocket from Florida", ("NASA", "Florida"), ""),
])
def test_search_plan(claim, terms, subject):
    plan = search_plan(claim)
    assert (plan.terms, plan.subject, plan.search) == (terms, subject, "subject")


def test_search_plan_of_version_1_0(monkeypatch):
    monkeypatch.setattr(config, "SEARCH", "terms")
    plan = search_plan("Scientists FINALLY admit water boils at 100 degrees Celsius")
    assert plan == SearchPlan(("Scientists FINALLY", "Celsius"))  # no subject, shouting is a name


@pytest.mark.parametrize("title, name, match", [
    ("Meteora (album)", "Meteora", 2),
    ("Canberra", "Canberra", 2),
    ("The Mighty Ducks (film)", "The Mighty Ducks", 2),
    ("Linkin Park", "Linkin Park's", 2),
    ("Fall of the Berlin Wall", "The Berlin Wall", 1),
    ("University of Canberra", "Canberra", 0),  # one word: the title must be the name
    ("1996 Mount Everest disaster", "Mount Everest", 0),  # two words more
    ("Everest (2015 film)", "Mount Everest", 0),
])
def test_title_match(title, name, match):
    assert title_match(title, name) == match


def page(title, text):
    return {"title": title, "url": page_url(title), "text": text}


PROSE = "This page has a full sentence of prose about its subject in it."


def test_page_to_read_prefers_the_subject_then_other_names_then_prose():
    plan = search_plan("Canberra is the capital of Australia")
    pages = [page("University of Canberra", PROSE), page("Australia", PROSE), page("Canberra", PROSE)]
    assert page_to_read(pages, plan)["title"] == "Canberra"
    assert page_to_read(pages[:2], plan)["title"] == "Australia"
    lists = [page("List of capitals", "Canberra\nSydney"), page("Capital city", PROSE)]
    assert page_to_read(lists, plan)["title"] == "Capital city"  # a list page has no passage
    assert page_to_read(lists[:1], plan)["title"] == "List of capitals"


def test_split_passages_skips_headings_and_stops_at_see_also():
    passages = split_passages(PAGES["Germany"])
    assert passages == [
        "Germany is a country in Central Europe. It lies between the Baltic and North "
        "seas to the north and the Alps to the south. Its capital and largest city is "
        "Berlin, and Germany has about 83 million inhabitants.",
        "The Holy Roman Empire was dissolved in 1806 during the Napoleonic Wars. "
        "Germany was reunified on 3 October 1990, ending the division of the country.",
    ]


def test_page_url():
    assert page_url("Donald Trump") == "https://en.wikipedia.org/wiki/Donald_Trump"
    assert page_url("Paris (disambiguation)") == "https://en.wikipedia.org/wiki/Paris_(disambiguation)"


def test_wikipedia_evidence_is_ranked_and_capped(monkeypatch):
    monkeypatch.setattr(config, "TOP_PASSAGES", 2)
    requests = []

    def handler(request):
        requests.append(request)
        return wikipedia_handler(PAGES)(request)

    result = make_retriever(handler).retrieve(CLAIM)
    assert result.query == "Paris Germany"
    assert not result.failed and result.warnings == []
    assert len(result.evidence) == 2
    assert [e.source for e in result.evidence] == ["wikipedia", "wikipedia"]
    assert result.evidence[0].similarity >= result.evidence[1].similarity > 0
    assert {e.title for e in result.evidence} <= {"Germany", "Paris"}
    assert result.evidence[0].url.startswith("https://en.wikipedia.org/wiki/")
    # One search with the introductions, then the page titled with the
    # claim's subject in full (the first result in version 1.0's "terms" search).
    assert [r.url.params.get("generator") or r.url.params["titles"] for r in requests] == [
        "search", "Paris"]


def test_user_agent_is_sent():
    seen = []

    def handler(request):
        seen.append(request.headers.get("user-agent"))
        return wikipedia_handler(PAGES)(request)

    client = make_client(transport=httpx.MockTransport(handler))
    Retriever(FakeEmbedder(), client=client, cache=NoCache(), factcheck_key="",
              wikipedia_interval=0).retrieve(CLAIM)
    assert seen and set(seen) == {config.USER_AGENT}


def test_no_page_found_is_not_a_failure():
    result = make_retriever(wikipedia_handler(PAGES, searches={})).retrieve(CLAIM)
    assert result.evidence == []
    assert not result.failed and result.warnings == []


@pytest.mark.parametrize("search", ["subject", "terms"])
def test_falls_back_to_the_first_term(monkeypatch, search):
    monkeypatch.setattr(config, "SEARCH", search)
    log = []
    handler = wikipedia_handler(PAGES, searches={"Paris": ["Paris"]}, log=log)
    result = make_retriever(handler).retrieve(CLAIM)
    searched = [entry["gsrsearch"] for entry in log if entry.get("generator") == "search"]
    assert searched == ["Paris Germany", "Paris"]  # the subject, or the first term
    assert {e.title for e in result.evidence} == {"Paris"}
    assert result.query == {"subject": "Paris Germany | Paris", "terms": "Paris Germany"}[search]


EVEREST = {
    "List of first ascents of Mount Everest": "Mount Everest\nAconcagua\nDenali",
    "Tomas Olsson": (
        "Tomas Olsson was a Swedish extreme skier who climbed Mount Everest and "
        "Aconcagua. He died on Everest in 2006 during a ski descent."
    ),
    "Mount Everest": (
        "Mount Everest is Earth's highest mountain above sea level. Its elevation "
        "of 8,848.86 m was most recently established in 2020 by Chinese and Nepali "
        "authorities."
    ),
}
EVEREST_CLAIM = "Mount Everest is 6,120 metres tall, lower than Aconcagua in Argentina"


def test_subject_is_searched_alone_when_no_page_has_its_title():
    log = []
    handler = wikipedia_handler(EVEREST, searches={
        "Mount Everest Aconcagua Argentina": ["List of first ascents of Mount Everest", "Tomas Olsson"],
        "Mount Everest": ["Mount Everest", "Tomas Olsson"],
    }, log=log)
    result = make_retriever(handler).retrieve(EVEREST_CLAIM)
    assert [e.get("gsrsearch") or e["titles"] for e in log] == [
        "Mount Everest Aconcagua Argentina", "Mount Everest", "Mount Everest"]  # the last: page read
    assert result.query == "Mount Everest Aconcagua Argentina | Mount Everest"
    assert any("8,848.86 m" in e.text for e in result.evidence)


def test_subject_search_is_dropped_without_a_page_titled_with_it():
    log = []
    handler = wikipedia_handler(EVEREST, searches={
        "Mount Everest Aconcagua Argentina": ["Tomas Olsson"],
        "Mount Everest": ["List of first ascents of Mount Everest"],  # one word more: no match
    }, log=log)
    result = make_retriever(handler).retrieve(EVEREST_CLAIM)
    assert result.query == "Mount Everest Aconcagua Argentina | Mount Everest"
    assert {e.title for e in result.evidence} == {"Tomas Olsson"}
    assert [e["titles"] for e in log if "titles" in e] == ["Tomas Olsson"]


def test_failed_subject_search_keeps_the_first_search():
    def handler(request):
        if request.url.params.get("gsrsearch") == "Mount Everest":
            return httpx.Response(500)
        return wikipedia_handler(EVEREST, searches={
            "Mount Everest Aconcagua Argentina": ["Tomas Olsson"]})(request)

    result = make_retriever(handler).retrieve(EVEREST_CLAIM)
    assert not result.failed
    assert {e.title for e in result.evidence} == {"Tomas Olsson"}
    assert result.warnings == [
        "Wikipedia answered with HTTP 500; the claim's subject was not searched on its own."]


def test_terms_search_reads_the_first_result(monkeypatch):
    monkeypatch.setattr(config, "SEARCH", "terms")
    log = []
    handler = wikipedia_handler(EVEREST, searches={
        "Mount Everest Aconcagua Argentina": ["List of first ascents of Mount Everest", "Tomas Olsson"],
    }, log=log)
    result = make_retriever(handler).retrieve(EVEREST_CLAIM)
    assert [e.get("gsrsearch") or e["titles"] for e in log] == [
        "Mount Everest Aconcagua Argentina", "List of first ascents of Mount Everest"]
    assert result.query == "Mount Everest Aconcagua Argentina"


def test_timeout_gives_a_warning_not_an_error():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    result = make_retriever(handler).retrieve(CLAIM)
    assert result.evidence == [] and result.failed
    assert result.warnings == [
        f"Wikipedia did not answer within {config.TIMEOUT_S:g} s; claims were checked "
        "without Wikipedia evidence."
    ]


def test_mediawiki_error_answer_is_a_failure():
    def handler(request):
        return httpx.Response(200, json={"error": {"code": "maxlag", "info": "busy"}})

    result = make_retriever(handler).retrieve(CLAIM)
    assert result.failed
    assert result.warnings[0].startswith("Wikipedia sent an unreadable answer")


def test_unreadable_page_leaves_the_introductions():
    def handler(request):
        if request.url.params.get("titles") == "Paris":  # the page read in full
            return httpx.Response(500)
        return wikipedia_handler(PAGES)(request)

    result = make_retriever(handler).retrieve(CLAIM)
    assert not result.failed
    assert {e.title for e in result.evidence} == {"Germany", "Paris"}
    introductions = [text.split("\n")[0] for text in PAGES.values()]
    assert all(any(e.text in intro for intro in introductions) for e in result.evidence)
    assert result.warnings == [
        "Wikipedia answered with HTTP 500; only the introductions of Wikipedia pages were read."
    ]


def test_rate_limit_is_retried_after_retry_after():
    calls = []

    def handler(request):
        calls.append(request.url.params.get("generator"))
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return wikipedia_handler(PAGES)(request)

    result = make_retriever(handler).retrieve(CLAIM)
    assert calls[:2] == ["search", "search"]
    assert result.evidence and result.warnings == []


def test_rate_limit_twice_is_a_failure():
    def handler(request):
        return httpx.Response(429, headers={"Retry-After": "0"})

    result = make_retriever(handler).retrieve(CLAIM)
    assert result.failed
    assert result.warnings == [
        "Wikipedia limited the request rate (HTTP 429); claims were checked without "
        "Wikipedia evidence."
    ]


def test_pacing_stops_at_the_deadline():
    retriever = make_retriever(wikipedia_handler(PAGES), interval=30)
    with pytest.raises(BudgetExceeded):  # the second request would wait 30 s
        retriever.retrieve(CLAIM, deadline=time.monotonic() + 5)


def test_best_ranked_page_is_read_in_full():
    log = []
    retriever = make_retriever(wikipedia_handler(PAGES, searches={"Paris Germany": ["Paris", "Germany"]}, log=log))
    retriever.retrieve(CLAIM)
    assert [entry.get("titles") for entry in log if "titles" in entry] == ["Paris"]


def test_missing_fact_check_key_skips_google():
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return wikipedia_handler(PAGES)(request)

    retriever = make_retriever(handler, key="")
    retriever.retrieve(CLAIM)
    assert retriever.sources == {"wikipedia": True, "factcheck": False}
    assert set(hosts) == {"en.wikipedia.org"}


FACT_CHECKS = {
    "claims": [
        {
            "text": "Paris is the capital of Germany",
            "claimant": "Social media posts",
            "claimReview": [{
                "publisher": {"name": "Example Check", "site": "example.org"},
                "url": "https://example.org/paris",
                "title": "No, Paris is not the capital of Germany",
                "textualRating": "False",
            }],
        },
        {"text": "A claim without a review"},
    ]
}


def test_fact_checks_are_parsed_and_ranked():
    def handler(request):
        if request.url.host == "factchecktools.googleapis.com":
            assert request.url.params["key"] == "secret-key"
            return httpx.Response(200, json=FACT_CHECKS)
        return wikipedia_handler(PAGES)(request)

    retriever = make_retriever(handler, key="secret-key")
    result = retriever.retrieve(CLAIM)
    checks = [e for e in result.evidence if e.source == "factcheck"]
    assert retriever.sources == {"wikipedia": True, "factcheck": True}
    assert len(checks) == 1
    check = checks[0]
    assert (check.text, check.rating, check.publisher, check.url) == (
        "Paris is the capital of Germany", "False", "Example Check", "https://example.org/paris"
    )
    assert check.similarity == pytest.approx(1.0)


def test_fact_check_failure_never_shows_the_key():
    def handler(request):
        if request.url.host == "factchecktools.googleapis.com":
            return httpx.Response(403, json={"error": {"message": "API key not valid"}})
        return wikipedia_handler(PAGES)(request)

    result = make_retriever(handler, key="secret-key").retrieve(CLAIM)
    assert not result.failed  # Wikipedia still answered
    assert result.warnings == [
        "Google Fact Check Tools answered with HTTP 403; claims were checked without "
        "published fact-checks."
    ]
    assert "secret-key" not in json.dumps(result.warnings)


def test_cache_answers_repeated_requests(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return wikipedia_handler(PAGES)(request)

    cache = DiskCache(tmp_path, max_age_days=30)
    first = make_retriever(handler, cache=cache).retrieve(CLAIM)
    count = len(calls)
    second = make_retriever(handler, cache=cache).retrieve(CLAIM)
    assert len(calls) == count  # nothing sent the second time
    assert [e.text for e in second.evidence] == [e.text for e in first.evidence]


def test_stale_cache_stands_in_when_wikipedia_is_down(tmp_path):
    cache = DiskCache(tmp_path, max_age_days=30)
    make_retriever(wikipedia_handler(PAGES), cache=cache).retrieve(CLAIM)
    for path in tmp_path.rglob("*.json"):  # make every entry 31 days old
        entry = json.loads(path.read_text(encoding="utf-8"))
        entry["saved"] = time.time() - 31 * 86_400
        path.write_text(json.dumps(entry), encoding="utf-8")

    def down(request):
        raise httpx.ConnectError("offline", request=request)

    result = make_retriever(down, cache=cache).retrieve(CLAIM)
    assert result.evidence and not result.failed
    assert result.warnings == ["Wikipedia could not be reached; older cached results were used."]


def test_cache_ignores_entries_older_than_max_age(tmp_path):
    cache = DiskCache(tmp_path, max_age_days=1)
    cache.set("key", {"a": 1})
    assert cache.get("key") == {"a": 1}
    path = next(tmp_path.rglob("*.json"))
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["saved"] -= 2 * 86_400
    path.write_text(json.dumps(entry), encoding="utf-8")
    assert cache.get("key") is None
    assert cache.get("key", allow_stale=True) == {"a": 1}


def test_budget_exceeded_before_a_request():
    with pytest.raises(BudgetExceeded):
        make_retriever(wikipedia_handler(PAGES)).retrieve(CLAIM, deadline=time.monotonic() - 1)
