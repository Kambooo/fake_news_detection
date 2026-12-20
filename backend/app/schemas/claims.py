from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

ClaimVerdict = Literal["SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_EVIDENCE"]
Stance = Literal["SUPPORTED", "CONTRADICTED"]


class NumberCheck(BaseModel):
    """A passage about the claim's subject that gives another value of the
    same quantity (claims/numbers.py)."""

    kind: Literal["length", "temperature", "year"]
    # height, length, depth, width, boiling point, freezing point; for years
    # the event word ("fell", "born").
    property: str
    # The values as written: the claim's, and the passage's of that quantity.
    claim: str
    passage: list[str]
    # It counts as a contradiction: the passage is relevant and the check is
    # set to decide (CLAIM_NUMBER_CHECK); otherwise it is shown only.
    decides: bool


class EvidenceItem(BaseModel):
    source: Literal["wikipedia", "factcheck"]
    title: str
    url: str
    # A Wikipedia passage, or the claim a fact-checker reviewed.
    text: str
    # Cosine similarity of claim and evidence (sentence embeddings).
    similarity: float
    # NLI probabilities that the evidence entails / is neutral to /
    # contradicts the claim.
    entailment: float
    neutral: float
    contradiction: float
    # similarity >= the relevance threshold: only relevant evidence may decide.
    relevant: bool
    # What this item says on its own; None if it decides nothing.
    stance: Stance | None
    # The strongest item of a side that decided the verdict (or a conflict).
    decisive: bool
    # Fact checks only: the publisher's rating as written, the publisher, and
    # P(the claim entails the reviewed claim), which a FALSE rating needs.
    rating: str | None = None
    publisher: str | None = None
    claim_implies_reviewed: float | None = None
    # Wikipedia passages: the number check's mismatch, if any (module version 1.1).
    number_check: NumberCheck | None = None


class ClaimResult(BaseModel):
    index: int
    # The sentence as written and its character offsets in the article.
    text: str
    start: int
    end: int
    # What was checked: the sentence, or the reported content of "X said that Y".
    checked: str
    signals: list[Literal["name", "number", "date"]]
    # The Wikipedia search terms ("" if the claim was not checked).
    query: str
    verdict: ClaimVerdict
    # Some relevant evidence supports and some contradicts the claim.
    conflict: bool
    # Why the verdict is NOT_ENOUGH_EVIDENCE; None otherwise.
    note: str | None
    evidence: list[EvidenceItem]


class ClaimSummary(BaseModel):
    supported: int
    contradicted: int
    not_enough_evidence: int
    conflicts: int
    claims_checked: int
    # Claims cut off by the time limit for one article.
    not_checked: int
    # Check-worthy sentences, before the limit on claims per article.
    claims_found: int
    sentences: int
    # Sentences skipped per reason (too_short, opinion, pronoun, ...).
    skipped: dict[str, int]
    # The text was conversational (services/text_profile.py) and its claims
    # were taken out of personal frames ("my friend told me that Y"); False
    # for checks saved before this existed.
    informal: bool = False


class ClaimThresholds(BaseModel):
    support: float
    contradict: float
    relevance: float


class ClaimCheckVersions(BaseModel):
    module: str
    nli_model: str
    embedder: str
    thresholds: ClaimThresholds
    top_passages: int
    max_claims: int
    # Switches of module version 1.1 (claims/config.py); checks saved by
    # version 1.0 had none, which is what these defaults say.
    search: Literal["subject", "terms"] = "terms"
    cleanup: bool = False
    number_check: Literal["decide", "show", "off"] = "off"
    # Handling of conversational text (claims/config.INFORMAL); checks saved
    # before it existed had none.
    informal: bool = False


class ClaimCheckResponse(BaseModel):
    """Per-claim verdicts and their counts. Deliberately no overall FAKE/REAL
    and no combined score: this is a second signal next to the style models."""

    id: int | None
    claims: list[ClaimResult]
    summary: ClaimSummary
    # Which outside services were asked.
    sources: dict[str, bool]
    warnings: list[str]
    processing_ms: float
    versions: ClaimCheckVersions


class ClaimCheckDetail(ClaimCheckResponse):
    created_at: datetime
    article: str


class ClaimCheckItem(BaseModel):
    """A saved claim check in the list; the article is shortened."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    preview: str
    article_length: int
    claims_checked: int
    supported: int
    contradicted: int
    not_enough_evidence: int
    processing_ms: float


class ClaimCheckPage(BaseModel):
    items: list[ClaimCheckItem]
    total: int
    page: int
    page_size: int
    pages: int
