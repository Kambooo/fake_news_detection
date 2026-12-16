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
    make_client,
    page_url,
    query_terms,
    split_passages,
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
    # One search with the introductions, then the first page in full.
    assert [r.url.params.get("generator") or r.url.params["titles"] for r in requests] == [
        "search", "Germany"]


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


def test_falls_back_to_the_first_term():
    log = []
    handler = wikipedia_handler(PAGES, searches={"Paris": ["Paris"]}, log=log)
    result = make_retriever(handler).retrieve(CLAIM)
    searched = [entry["gsrsearch"] for entry in log if entry.get("generator") == "search"]
    assert searched == ["Paris Germany", "Paris"]
    assert {e.title for e in result.evidence} == {"Paris"}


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


def test_unreadable_first_page_leaves_the_introductions():
    def handler(request):
        if request.url.params.get("titles") == "Germany":
            return httpx.Response(500)
        return wikipedia_handler(PAGES)(request)

    result = make_retriever(handler).retrieve(CLAIM)
    assert not result.failed
    assert {e.title for e in result.evidence} == {"Germany", "Paris"}
    assert all(e.text in (PAGES["Germany"] + PAGES["Paris"]).split("\n")[0] + PAGES["Paris"]
               for e in result.evidence)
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
