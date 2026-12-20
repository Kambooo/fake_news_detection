"""Find evidence for a claim: Wikipedia, and Google Fact Check Tools if a key is set.

Wikipedia (MediaWiki API), two or three requests per claim:

1. **Query.** The claim's names (runs of capitalised words) and years; without
   names, its first content words. The search engine wants every word of the
   query in a page, so the raw sentence would usually find nothing. In the
   "subject" search (config.SEARCH; "terms" is the default), an all-capital
   word of SHOUTED_MIN_LETTERS letters or more ("FINALLY") is not a name,
   and the claim's subject is the name it opens with ("Mount Everest
   is...", "The Berlin Wall fell...", "Canberra is...": see _subject).
2. **Search.** One request returns the top TOP_PAGES pages with their
   introductions (``generator=search`` with ``prop=extracts&exintro``). If
   the query finds nothing and has several terms, its first term alone is
   searched. In the "subject" search, when no page found is titled with the
   subject (title_match), the subject is searched alone first; its pages are
   used if one of them is titled with it, or if the query found nothing.
   Every name in one query finds pages that mention them all, such as lists
   and biographies, not the page about the subject.
3. **One page in full.** Another request reads one page's whole text (the API
   returns whole pages one per request), up to "See also" or "References":
   the first result in the "terms" search; in the "subject" search, the page
   titled with the subject, else with another of the claim's names, else the
   first whose introduction has a passage (list pages have none), else the
   first.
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

import re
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


# After a single first word, these make it the claim's subject ("Canberra is
# the capital..."); other first words are often capitalised common words
# ("Officials said...", "Pure water boils...").
_SUBJECT_VERBS = {"is", "was", "are", "were", "has", "had", "have"}
_QUALIFIER = re.compile(r"\s*\([^()]*\)\s*$")  # "Meteora (album)"
_POSSESSIVE = re.compile(r"['’]s$", re.IGNORECASE)


def _shouted(word):
    """An all-capital word of SHOUTED_MIN_LETTERS letters or more ("FINALLY")."""
    return word.isalpha() and word.isupper() and len(word) >= config.SHOUTED_MIN_LETTERS


def _name_runs(tokens, shouting=False):
    """(position of the first word, words) of every run of capitalised words.
    With shouting, shouted words (_shouted) are ordinary words."""
    runs, run = [], []
    for position, word in enumerate(tokens):
        if is_name(word, False) and not (shouting and _shouted(word)):
            run.append(word)
            continue
        if run:
            runs.append((position - len(run), run))
            run = []
    if run:
        runs.append((len(tokens) - len(run), run))
    return runs


def query_terms(text, shouting=False, informal=False):
    """Search terms for a claim: names and years, else its first content words.

    Unlike in extract.signals, a capitalised first word counts as a name here:
    many sentences start with one ("Paris is...", "Russia denied..."), and a
    common word that is only capitalised there ("Officials said...") costs
    little, because a search that finds nothing is repeated with the first term.
    With shouting, shouted words are not names (the "subject" search).
    informal (a claim from a conversational text, config.INFORMAL): chat is
    often written in lower case, so a claim whose only name is its capitalised
    first word ("The berlin wall fell in 1989") is searched by its content
    words and year, not by "The" or the year alone.
    """
    tokens = words(text)
    names = [" ".join(run) for _, run in _name_runs(tokens, shouting)]
    years = [w for w in tokens if len(w) == 4 and w.isdigit() and w[:2] in _YEAR_PREFIXES]
    if informal and config.INFORMAL and all(n == tokens[0] for n in names):
        content = [w for w in tokens if w.isalpha() and len(w) > 2 and w.lower() not in STOP_WORDS]
        return content[:4] + years[:1]
    terms = list(dict.fromkeys(names))[:4] + list(dict.fromkeys(years))[:1]
    if not terms:
        terms = [w for w in tokens if w.isalpha() and len(w) > 2 and w.lower() not in STOP_WORDS][:4]
    return terms


@dataclass(frozen=True)
class SearchPlan:
    """The Wikipedia searches for one claim."""

    terms: tuple[str, ...]  # searched together
    subject: str = ""  # searched alone if no page found has it as its title
    names: tuple[str, ...] = ()  # pages titled with one of them are read in full first
    search: str = "terms"  # config.SEARCH when the plan was made


def _subject(tokens, runs):
    """The name a claim opens with, after "The" if any: "Mount Everest is...",
    "The Berlin Wall fell...". A single word is a subject only before is, was,
    has... ("Canberra is...", "The Beatles were..."), since a sentence's first
    word is capitalised anyway ("Officials said", "The French government")."""
    if not runs:
        return ""
    start, run = runs[0]
    lead = start == 1 and tokens[0].lower() == "the"
    if start != 0 and not lead:
        return ""
    after = start + len(run)
    if len(run) == 1 and (after >= len(tokens) or tokens[after].lower() not in _SUBJECT_VERBS):
        return ""
    return " ".join(tokens[:after] if lead else run)


def claim_subject(text):
    """(subject, names) of a claim, as the "subject" search finds them (shouted
    words are no names)."""
    tokens = words(text)
    runs = _name_runs(tokens, shouting=True)
    return _subject(tokens, runs), tuple(dict.fromkeys(" ".join(run) for _, run in runs))


def search_plan(text, informal=False):
    """What to search for a claim, as config.SEARCH says."""
    if config.SEARCH != "subject":
        return SearchPlan(tuple(query_terms(text, informal=informal)))
    subject, names = claim_subject(text)
    return SearchPlan(tuple(query_terms(text, shouting=True, informal=informal)), subject, names, "subject")


def _title_words(text):
    """Lower-case words without stop words and "'s": "The Mighty Ducks" -> {mighty, ducks}."""
    return {_POSSESSIVE.sub("", w.lower()) for w in words(text) if w.lower() not in STOP_WORDS}


def title_match(title, name):
    """2 if a page title is the name, without a qualifier such as "(album)":
    "Meteora (album)" for "Meteora"; 1 if it adds one word to a name of
    several words: "Fall of the Berlin Wall" for "Berlin Wall" (a single word
    would also match "University of Canberra" for "Canberra"); else 0."""
    title_words, name_words = _title_words(_QUALIFIER.sub("", title)), _title_words(name)
    if not name_words:
        return 0
    if title_words == name_words:
        return 2
    if len(name_words) > 1 and name_words < title_words and len(title_words) == len(name_words) + 1:
        return 1
    return 0


def page_to_read(pages, plan):
    """The page read in full in the "subject" search: titled with the subject,
    else with another of the claim's names (exact titles first, then search
    order), else the first page whose introduction has a passage, else the first."""

    def rank(page):
        subject = title_match(page["title"], plan.subject) if plan.subject else 0
        return subject, max((title_match(page["title"], n) for n in plan.names), default=0)

    best = max(pages, key=rank)  # the first of equals
    if rank(best) > (0, 0):
        return best
    return next((page for page in pages if split_passages(page["text"])), pages[0])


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

    def retrieve(self, text, deadline=None, informal=False):
        """Evidence for one claim. Raises BudgetExceeded when time is up.
        informal: the claim comes from a conversational text (query_terms)."""
        plan = search_plan(text, informal)
        result = Retrieval(query=" ".join(plan.terms))
        asked = failed = 0

        asked += 1
        passages = []
        try:
            passages = self._wikipedia(text, plan, result, deadline)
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

    def _wikipedia(self, text, plan, result, deadline):
        if not plan.terms:
            return []
        query = " ".join(plan.terms)
        pages, stale = self.wikipedia.search(query, deadline)
        searched = [query]
        subject = plan.subject
        if subject and subject != query and not any(title_match(p["title"], subject) for p in pages):
            searched.append(subject)
            try:
                found, stale_subject = self.wikipedia.search(subject, deadline)
            except RetrievalError as exc:
                if not pages:
                    raise
                found, stale_subject = [], False
                result.warnings.append(f"{exc}; the claim's subject was not searched on its own.")
            stale = stale or stale_subject
            if not pages or any(title_match(p["title"], subject) for p in found):
                titles = {p["title"] for p in found}
                pages = found + [p for p in pages if p["title"] not in titles]
        if not pages and len(plan.terms) > 1 and plan.terms[0] not in searched:
            pages, stale_retry = self.wikipedia.search(plan.terms[0], deadline)
            searched.append(plan.terms[0])
            stale = stale or stale_retry
        if plan.search == "subject":  # every search made ("terms": the first only, as in 1.0)
            result.query = " | ".join(searched)
        texts = list(pages)  # the introductions
        if pages:
            read = page_to_read(pages, plan) if plan.search == "subject" else pages[0]
            try:
                full, page_stale = self.wikipedia.page(read["title"], deadline)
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
