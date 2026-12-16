"""Find evidence for a claim: Wikipedia, and Google Fact Check Tools if a key is set.

Wikipedia (MediaWiki API), two requests per claim:

1. **Query.** The claim's names (runs of capitalised words) and years; without
   names, its first content words. The search engine wants every word of the
   query in a page, so the raw sentence would usually find nothing.
2. **Search.** One request returns the top TOP_PAGES pages with their
   introductions (``generator=search`` with ``prop=extracts&exintro``). If
   the query finds nothing and has several terms, its first term alone is
   searched.
3. **First page in full.** A second request reads the best page's whole text
   (the API returns whole pages one per request), up to "See also" or
   "References".
4. **Passages.** Each paragraph is cut into passages of PASSAGE_SENTENCES
   sentences. Long pages ("Donald Trump") have hundreds, so only the
   MAX_PASSAGES_PER_PAGE that share the most words with the claim are kept.
5. **Ranking.** Cosine similarity of sentence embeddings (all-MiniLM-L6-v2)
   between the claim and each passage. The TOP_PASSAGES most similar go to the
   NLI model with their similarity, which the relevance gate in verify.py uses.

Google Fact Check Tools (``claims:search``), only if FACTCHECK_API_KEY is set:
published fact-checks of similar claims, with the publisher's rating as written.

Requests to one service are made one at a time and paced to its rate limit
(config.WIKIPEDIA_INTERVAL_S); HTTP 429/503 is retried once after the
Retry-After time; every request has a timeout; answers are cached on disk
(cache.py). A failing source never fails the request: the claim is checked
with what is available, and a warning says what is missing.
"""

import threading
import time
from dataclasses import dataclass, field
from urllib.parse import quote

import httpx
import numpy as np

from app.services.claims import config
from app.services.claims.cache import DiskCache
from app.services.claims.extract import is_name, sentence_tokenizer, words
from app.services.preprocessing import STOP_WORDS


class RetrievalError(Exception):
    """A source could not be reached or answered with an error."""


class BudgetExceeded(Exception):
    """The article's time budget ran out before this request."""


@dataclass
class Evidence:
    source: str  # "wikipedia" or "factcheck"
    title: str
    url: str
    text: str  # the passage, or the claim a fact-checker reviewed
    similarity: float = 0.0
    rating: str | None = None  # fact checks: the publisher's rating, as written
    publisher: str | None = None


@dataclass
class Retrieval:
    query: str = ""
    evidence: list[Evidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failed: bool = False  # every source asked failed (rather than found nothing)


# --- Query and passages ---

_YEAR_PREFIXES = {"15", "16", "17", "18", "19", "20"}
_END_SECTIONS = {
    "see also", "references", "notes", "external links", "further reading",
    "bibliography", "sources", "citations", "footnotes",
}


def query_terms(text):
    """Search terms for a claim: names and years, else its first content words.

    Unlike in extract.signals, a capitalised first word counts as a name here:
    many sentences start with one ("Paris is...", "Russia denied..."), and a
    common word that is only capitalised there ("Officials said...") costs
    little, because a search that finds nothing is repeated with the first term.
    """
    tokens = words(text)
    names, run = [], []
    for word in tokens:
        if is_name(word, False):
            run.append(word)
        elif run:
            names.append(" ".join(run))
            run = []
    if run:
        names.append(" ".join(run))
    years = [w for w in tokens if len(w) == 4 and w.isdigit() and w[:2] in _YEAR_PREFIXES]
    terms = list(dict.fromkeys(names))[:4] + list(dict.fromkeys(years))[:1]
    if not terms:
        terms = [w for w in tokens if w.isalpha() and len(w) > 2 and w.lower() not in STOP_WORDS][:4]
    return terms


def keywords(text):
    return {w.lower() for w in words(text) if len(w) > 2 and w.lower() not in STOP_WORDS}


def split_passages(page_text):
    """Passages of up to PASSAGE_SENTENCES sentences, paragraph by paragraph."""
    tokenizer = sentence_tokenizer()
    passages = []
    for paragraph in page_text.split("\n"):
        paragraph = paragraph.strip()
        if paragraph.lower().rstrip(":") in _END_SECTIONS:
            break
        if len(words(paragraph)) < config.MIN_CLAIM_WORDS:  # headings, list items
            continue
        sentences = [paragraph[s:e] for s, e in tokenizer.span_tokenize(paragraph)]
        for i in range(0, len(sentences), config.PASSAGE_SENTENCES):
            passages.append(" ".join(sentences[i:i + config.PASSAGE_SENTENCES]))
    return passages


def most_overlapping(passages, claim_keywords, limit):
    """The passages sharing the most keywords with the claim (at least one)."""
    scored = []
    for position, passage in enumerate(passages):
        overlap = len(claim_keywords & keywords(passage))
        if overlap:
            scored.append((-overlap, position, passage))
    return [passage for _, _, passage in sorted(scored)[:limit]]


def page_url(title):
    return config.WIKIPEDIA_PAGE_URL + quote(title.replace(" ", "_"), safe="()_,'-:.!")


# --- Services ---

def _describe(name, exc):
    """A message without the request URL (it can contain the Fact Check key)."""
    if isinstance(exc, httpx.TimeoutException):
        return f"{name} did not answer within {config.TIMEOUT_S:g} s"
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code == 429:
            return f"{name} limited the request rate (HTTP 429)"
        return f"{name} answered with HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.HTTPError):
        return f"{name} could not be reached"
    return f"{name} sent an unreadable answer"


def _retry_after(response):
    """Seconds to wait after HTTP 429/503: the Retry-After header, else a default."""
    try:
        seconds = float(response.headers["retry-after"])
    except (KeyError, ValueError):  # missing, or an HTTP date
        seconds = config.RETRY_AFTER_DEFAULT_S
    return min(max(seconds, 0.0), config.RETRY_AFTER_MAX_S)


def _pause(seconds, deadline):
    if seconds <= 0:
        return
    if deadline is not None and time.monotonic() + seconds > deadline:
        raise BudgetExceeded
    time.sleep(seconds)


class Service:
    """One outside service: one request at a time, paced to interval seconds,
    one retry after HTTP 429/503, and the disk cache (a stale entry is used
    when the service fails)."""

    def __init__(self, name, client, cache, interval):
        self.name = name
        self.client = client
        self.cache = cache
        self.interval = interval
        self._lock = threading.Lock()
        self._last = float("-inf")

    def get_json(self, url, params, cache_key, deadline=None):
        """(answer, stale): stale is True when an old cached answer stood in.

        Raises BudgetExceeded if the article's time budget would run out
        while waiting for this request's turn."""
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached, False
        if deadline is not None and time.monotonic() > deadline:
            raise BudgetExceeded
        try:
            answer = self._fetch(url, params, deadline)
        except (httpx.HTTPError, ValueError) as exc:
            stale = self.cache.get(cache_key, allow_stale=True)
            if stale is not None:
                return stale, True
            raise RetrievalError(_describe(self.name, exc)) from None
        self.cache.set(cache_key, answer)
        return answer, False

    def _fetch(self, url, params, deadline):
        with self._lock:  # also holds back other requests during a Retry-After wait
            for attempt in (1, 2):
                _pause(self._last + self.interval - time.monotonic(), deadline)
                try:
                    response = self.client.get(url, params=params)
                finally:
                    self._last = time.monotonic()
                if response.status_code in (429, 503) and attempt == 1:
                    _pause(_retry_after(response), deadline)
                    continue
                break
        response.raise_for_status()
        answer = response.json()
        if isinstance(answer, dict) and "error" in answer:  # MediaWiki errors are HTTP 200
            raise ValueError(answer["error"])
        return answer


class Wikipedia:
    def __init__(self, client, cache, interval):
        self.service = Service("Wikipedia", client, cache, interval)

    def search(self, query, deadline=None):
        """(pages, stale): the top TOP_PAGES pages for query, best first, each
        {title, url, text} with its introduction as text."""
        params = {
            "action": "query", "generator": "search", "gsrsearch": query,
            "gsrlimit": config.TOP_PAGES, "gsrnamespace": 0,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": config.TOP_PAGES,
            "redirects": 1, "format": "json", "formatversion": 2,
        }
        answer, stale = self.service.get_json(
            config.WIKIPEDIA_API, params, f"wikipedia-intros|{config.TOP_PAGES}|{query}", deadline
        )
        pages = sorted(answer.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
        return [
            {"title": p["title"], "url": page_url(p["title"]), "text": p.get("extract") or ""}
            for p in pages if p.get("title") and not p.get("missing")
        ], stale

    def page(self, title, deadline=None):
        """({title, url, text} or None if the page does not exist, stale)"""
        params = {
            "action": "query", "prop": "extracts", "explaintext": 1,
            "exsectionformat": "plain", "titles": title, "redirects": 1,
            "format": "json", "formatversion": 2,
        }
        answer, stale = self.service.get_json(
            config.WIKIPEDIA_API, params, f"wikipedia-page|{title}", deadline
        )
        pages = answer.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or not pages[0].get("extract"):
            return None, stale
        page = pages[0]
        return {"title": page["title"], "url": page_url(page["title"]), "text": page["extract"]}, stale


class FactCheck:
    def __init__(self, client, cache, key):
        self.service = Service("Google Fact Check Tools", client, cache, config.FACTCHECK_INTERVAL_S)
        self.key = key

    def search(self, text, deadline=None):
        """(evidence, stale): the first review of each matching fact-checked claim."""
        query = text[:400]
        params = {"query": query, "languageCode": "en", "pageSize": 5, "key": self.key}
        answer, stale = self.service.get_json(
            config.FACTCHECK_API, params, f"factcheck|{query}", deadline
        )
        found = []
        for claim in answer.get("claims", []):
            reviews = claim.get("claimReview") or []
            if not reviews or not claim.get("text"):
                continue
            review = reviews[0]
            publisher = review.get("publisher") or {}
            found.append(Evidence(
                source="factcheck",
                title=review.get("title") or claim["text"],
                url=review.get("url", ""),
                text=claim["text"],
                rating=review.get("textualRating"),
                publisher=publisher.get("name") or publisher.get("site"),
            ))
        return found, stale


def make_client(transport=None):
    return httpx.Client(
        timeout=config.TIMEOUT_S,
        headers={"User-Agent": config.USER_AGENT},
        follow_redirects=True,
        transport=transport,
    )


class Retriever:
    def __init__(self, embedder, client=None, cache=None, factcheck_key=None,
                 wikipedia_interval=None):
        self.embedder = embedder
        self.client = client or make_client()
        if cache is None:
            cache = DiskCache(config.CACHE_DIR, config.CACHE_MAX_AGE_DAYS)
        if wikipedia_interval is None:
            wikipedia_interval = config.WIKIPEDIA_INTERVAL_S
        self.wikipedia = Wikipedia(self.client, cache, wikipedia_interval)
        key = config.FACTCHECK_API_KEY if factcheck_key is None else factcheck_key
        self.factcheck = FactCheck(self.client, cache, key) if key else None

    @property
    def sources(self):
        return {"wikipedia": True, "factcheck": self.factcheck is not None}

    def retrieve(self, text, deadline=None):
        """Evidence for one claim. Raises BudgetExceeded when time is up."""
        terms = query_terms(text)
        result = Retrieval(query=" ".join(terms))
        asked = failed = 0

        asked += 1
        passages = []
        try:
            passages = self._wikipedia(text, terms, result, deadline)
        except RetrievalError as exc:
            failed += 1
            result.warnings.append(f"{exc}; claims were checked without Wikipedia evidence.")

        checks = []
        if self.factcheck is not None:
            asked += 1
            try:
                checks, stale = self.factcheck.search(text, deadline)
                if stale:
                    result.warnings.append(_stale_warning("Google Fact Check Tools"))
            except RetrievalError as exc:
                failed += 1
                result.warnings.append(f"{exc}; claims were checked without published fact-checks.")

        result.failed = failed == asked
        result.evidence = self._rank(text, passages, checks)
        return result

    def _wikipedia(self, text, terms, result, deadline):
        if not terms:
            return []
        pages, stale = self.wikipedia.search(" ".join(terms), deadline)
        if not pages and len(terms) > 1:
            pages, stale_retry = self.wikipedia.search(terms[0], deadline)
            stale = stale or stale_retry
        texts = list(pages)  # the introductions
        if pages:
            try:
                full, page_stale = self.wikipedia.page(pages[0]["title"], deadline)
                stale = stale or page_stale
                if full is not None:
                    texts.append(full)
            except RetrievalError as exc:
                result.warnings.append(f"{exc}; only the introductions of Wikipedia pages were read.")
        if stale:
            result.warnings.append(_stale_warning("Wikipedia"))

        claim_keywords = keywords(text)
        passages, seen = [], set()
        for page in texts:
            for passage in most_overlapping(
                split_passages(page["text"]), claim_keywords, config.MAX_PASSAGES_PER_PAGE
            ):
                if passage not in seen:  # the first page's introduction is read twice
                    seen.add(passage)
                    passages.append(Evidence("wikipedia", page["title"], page["url"], passage))
        return passages

    def _rank(self, text, passages, checks):
        if not passages and not checks:
            return []
        items = passages + checks
        vectors = np.asarray(self.embedder.encode([text] + [e.text for e in items]))
        for item, similarity in zip(items, vectors[1:] @ vectors[0]):
            item.similarity = round(float(similarity), 4)
        top = sorted(passages, key=lambda e: -e.similarity)[:config.TOP_PASSAGES]
        return top + sorted(checks, key=lambda e: -e.similarity)[:3]


def _stale_warning(name):
    return f"{name} could not be reached; older cached results were used."
