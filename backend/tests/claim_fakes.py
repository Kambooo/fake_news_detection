"""Stand-ins for the claim check's models and outside services, so its tests
need neither PyTorch nor the network (rule 7 of the plan)."""

import copy
import re
import zlib

import httpx
import numpy as np

from app.services.claims.retrieve import BudgetExceeded, Retrieval

WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words are similar."""

    name = "fake-embedder"

    def __init__(self, dimensions=256):
        self.dimensions = dimensions

    def encode(self, texts):
        vectors = np.zeros((len(texts), self.dimensions))
        for row, text in enumerate(texts):
            for word in WORD.findall(text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimensions] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


class FakeNli:
    """P(entailment, neutral, contradiction) looked up by (premise, hypothesis);
    unknown pairs are neutral."""

    name = "fake-nli"

    def __init__(self, table=None, rules=None):
        self.table = table or {}
        self.rules = rules or []  # (function(premise, hypothesis) -> probs or None)
        self.calls = []

    def score(self, pairs):
        self.calls.append(list(pairs))
        rows = []
        for premise, hypothesis in pairs:
            probabilities = self.table.get((premise, hypothesis))
            for rule in self.rules:
                if probabilities is None:
                    probabilities = rule(premise, hypothesis)
            rows.append(probabilities or (0.05, 0.9, 0.05))
        return np.array(rows, dtype=float)


def intro(text):
    return text.split("\n")[0]


def search_answer(pages, titles):
    """A generator=search answer: the pages with their introductions, in the
    shuffled order the API uses, ranked by "index"."""
    found = [
        {"pageid": i, "ns": 0, "title": t, "index": i + 1, "extract": intro(pages[t])}
        for i, t in enumerate(titles) if t in pages
    ]
    return {"batchcomplete": True, "query": {"pages": found[::-1]}}


def page_answer(title, text):
    return {"query": {"pages": [{"pageid": 1, "ns": 0, "title": title, "extract": text}]}}


def wikipedia_handler(pages, searches=None, log=None):
    """A MockTransport handler serving searches (with introductions) and pages.

    pages: {title: text}; searches: {query: [titles]} (default: every page).
    """

    def handler(request):
        params = request.url.params
        if log is not None:
            log.append(dict(params))
        if request.url.host == "en.wikipedia.org" and params.get("generator") == "search":
            query = params["gsrsearch"]
            titles = list(pages) if searches is None else searches.get(query, [])
            return httpx.Response(200, json=search_answer(pages, titles))
        if request.url.host == "en.wikipedia.org" and params.get("prop") == "extracts":
            title = params["titles"]
            if title not in pages:
                return httpx.Response(200, json={"query": {"pages": [{"title": title, "missing": True}]}})
            return httpx.Response(200, json=page_answer(title, pages[title]))
        return httpx.Response(404)

    return handler


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), timeout=5)


class FakeRetriever:
    """Preset evidence per claim text; can fail or run out of time."""

    sources = {"wikipedia": True, "factcheck": False}

    def __init__(self, evidence=None, failed=(), budget_after=None):
        self.embedder = FakeEmbedder()
        self.evidence = evidence or {}
        self.failed = set(failed)
        self.budget_after = budget_after
        self.calls = 0

    def retrieve(self, text, deadline=None):
        self.calls += 1
        if self.budget_after is not None and self.calls > self.budget_after:
            raise BudgetExceeded
        if text in self.failed:
            return Retrieval(query=text, failed=True,
                             warnings=["Wikipedia did not answer within 10 s; claims were checked without Wikipedia evidence."])
        return Retrieval(query=f"query for {text}", evidence=copy.deepcopy(self.evidence.get(text, [])))
