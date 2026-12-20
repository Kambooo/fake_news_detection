"""Per-claim verdicts and the article summary.

Decision rule, for each claim over its evidence:

- **Relevance gate.** Only evidence whose similarity to the claim is at least
  T_RELEVANCE may decide. NLI models often call a passage on the same topic,
  but about another year or figure, a contradiction.
- **Wikipedia passage.** It supports the claim if P(entailment) >= T_SUPPORT
  and contradicts it if P(contradiction) >= T_CONTRADICT; T_CONTRADICT is
  stricter, because a wrong "contradicted" does more harm. (Should both hold,
  the larger probability wins; with the defaults they cannot, as
  0.8 + 0.9 > 1.)
- **Number check** (module version 1.1, numbers.py). With
  CLAIM_NUMBER_CHECK=decide, a relevant Wikipedia passage about the claim's
  subject that gives another length, temperature or year of the same event
  contradicts the claim, whatever the NLI model says; with "show" (the
  default) it is only shown.
- **Published fact-check** of a claim R. It decides only with an unambiguous
  rating (FALSE_RATINGS, TRUE_RATINGS) and only if the NLI model finds R to be
  the same claim in the direction the logic needs: a TRUE rating carries over
  to our claim C if R entails C; a FALSE rating if C entails R (if C implied R
  and R is false, C is false too). Otherwise it is shown as related evidence.
- **Verdict.** SUPPORTED if some evidence supports and none contradicts,
  CONTRADICTED the other way round; if both, NOT_ENOUGH_EVIDENCE with
  conflict = true, and the strongest evidence of each side is marked;
  otherwise NOT_ENOUGH_EVIDENCE.

The result counts the verdicts. There is no overall FAKE/REAL and no combined
score: the claim check is a second signal, never merged with the style models.
"""

import time
from dataclasses import dataclass

from app.services.claims import config, numbers
from app.services.claims.extract import extract_claims
from app.services.claims.retrieve import BudgetExceeded, claim_subject, title_match

MODULE_VERSION = "1.1"
# Version 1.1 added three switches (claims/config.py); these values give back
# version 1.0's behaviour, for before/after comparisons.
VERSION_1_0 = {"search": "terms", "cleanup": False, "number_check": "off"}


def switches():
    return {"search": config.SEARCH, "cleanup": config.CLEANUP, "number_check": config.NUMBER_CHECK}

SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
NOT_ENOUGH_EVIDENCE = "NOT_ENOUGH_EVIDENCE"
VERDICTS = (SUPPORTED, CONTRADICTED, NOT_ENOUGH_EVIDENCE)

# Publishers' ratings that map to a stance (lower case, trailing ".!" removed).
# Everything else ("Mostly false", "Half true", "Misleading", "Missing
# context", "Satire", ...) is shown as written and decides nothing.
FALSE_RATINGS = {
    "false", "pants on fire", "fake", "incorrect", "not true", "fabricated",
    "four pinocchios", "totally false", "completely false",
}
TRUE_RATINGS = {"true", "correct", "accurate", "geppetto checkmark"}


class EvidenceUnavailableError(RuntimeError):
    """No evidence could be retrieved for any claim because every source failed."""


def rating_stance(rating):
    key = (rating or "").strip().lower().rstrip(".!")
    if key in FALSE_RATINGS:
        return CONTRADICTED
    if key in TRUE_RATINGS:
        return SUPPORTED
    return None


@dataclass(frozen=True)
class Thresholds:
    support: float = config.T_SUPPORT
    contradict: float = config.T_CONTRADICT
    relevance: float = config.T_RELEVANCE


@dataclass
class Scored:
    evidence: object  # retrieve.Evidence
    entailment: float  # P(evidence entails claim)
    neutral: float
    contradiction: float
    relevant: bool
    stance: str | None  # SUPPORTED, CONTRADICTED or None (decides nothing)
    strength: float  # the probability behind the stance
    claim_implies_reviewed: float | None = None  # fact checks: P(claim entails R)
    decisive: bool = False
    # numbers.check's mismatch, with "decides": it counts as a contradiction
    number_check: dict | None = None


def passage_stance(entailment, contradiction, thresholds):
    supports = entailment >= thresholds.support
    contradicts = contradiction >= thresholds.contradict
    if supports and contradicts:
        return (SUPPORTED, entailment) if entailment >= contradiction else (CONTRADICTED, contradiction)
    if supports:
        return SUPPORTED, entailment
    if contradicts:
        return CONTRADICTED, contradiction
    return None, 0.0


def fact_check_stance(rating, reviewed_implies_claim, claim_implies_reviewed, thresholds):
    stance = rating_stance(rating)
    if stance == SUPPORTED and reviewed_implies_claim >= thresholds.support:
        return SUPPORTED, reviewed_implies_claim
    if stance == CONTRADICTED and claim_implies_reviewed >= thresholds.support:
        return CONTRADICTED, claim_implies_reviewed
    return None, 0.0


def score_evidence(nli, claim, evidence, thresholds):
    """NLI scores and stance of each evidence item for one claim."""
    pairs = [(e.text, claim) for e in evidence]
    checks = [i for i, e in enumerate(evidence) if e.source == "factcheck"]
    pairs += [(claim, evidence[i].text) for i in checks]  # does the claim imply R?
    probabilities = nli.score(pairs) if pairs else []
    backward = {i: float(probabilities[len(evidence) + k][0]) for k, i in enumerate(checks)}

    scored = []
    for i, e in enumerate(evidence):
        entailment, neutral, contradiction = (float(p) for p in probabilities[i])
        if e.source == "factcheck":
            stance, strength = fact_check_stance(e.rating, entailment, backward[i], thresholds)
        else:
            stance, strength = passage_stance(entailment, contradiction, thresholds)
        scored.append(Scored(
            evidence=e,
            entailment=round(entailment, 4),
            neutral=round(neutral, 4),
            contradiction=round(contradiction, 4),
            relevant=e.similarity >= thresholds.relevance,
            stance=stance,
            strength=strength,
            claim_implies_reviewed=round(backward[i], 4) if i in backward else None,
        ))
    return scored


def add_number_checks(claim, scored, mode=None):
    """The number check of each Wikipedia passage (numbers.py). In "decide" mode
    a relevant passage with a mismatch contradicts the claim, whatever the NLI
    model says (strength 1: a rule, not a probability)."""
    mode = mode or config.NUMBER_CHECK
    if mode == "off":
        return
    subject, names = claim_subject(claim)
    about = [subject] if subject else list(names[:1])
    for s in scored:
        e = s.evidence
        if e.source != "wikipedia":
            continue
        on_page = any(title_match(e.title, n) for n in [subject, *names] if n)
        found = numbers.check(claim, e.text, about, on_page)
        if found is None:
            continue
        s.number_check = {**found, "decides": mode == "decide" and s.relevant}
        if s.number_check["decides"]:
            s.stance, s.strength = CONTRADICTED, 1.0


def decide(scored):
    """(verdict, conflict) from scored evidence; marks the decisive items."""
    supporting = [s for s in scored if s.relevant and s.stance == SUPPORTED]
    contradicting = [s for s in scored if s.relevant and s.stance == CONTRADICTED]
    strongest = [max(side, key=lambda s: s.strength) for side in (supporting, contradicting) if side]
    for s in strongest:
        s.decisive = True
    if supporting and contradicting:
        return NOT_ENOUGH_EVIDENCE, True
    if supporting:
        return SUPPORTED, False
    if contradicting:
        return CONTRADICTED, False
    return NOT_ENOUGH_EVIDENCE, False


def _note(verdict, conflict, retrieval, scored):
    if verdict != NOT_ENOUGH_EVIDENCE:
        return None
    if conflict:
        return "Some evidence supports the claim and some contradicts it."
    if retrieval.failed:
        return "Evidence could not be retrieved."
    if not scored:
        return "No matching Wikipedia page was found."
    if not any(s.relevant for s in scored):
        return "No passage was close enough to the claim to decide."
    return "The closest passages neither clearly support nor clearly contradict the claim."


def _evidence_json(s):
    e = s.evidence
    return {
        "source": e.source,
        "title": e.title,
        "url": e.url,
        "text": e.text,
        "similarity": e.similarity,
        "entailment": s.entailment,
        "neutral": s.neutral,
        "contradiction": s.contradiction,
        "relevant": s.relevant,
        "stance": s.stance,
        "decisive": s.decisive,
        "rating": e.rating,
        "publisher": e.publisher,
        "claim_implies_reviewed": s.claim_implies_reviewed,
        "number_check": s.number_check,
    }


def _claim_json(index, claim, query, verdict, conflict, note, scored):
    # Decisive evidence first, then the most similar.
    ordered = sorted(scored, key=lambda s: (not s.decisive, -s.evidence.similarity))
    return {
        "index": index,
        "text": claim.text,
        "start": claim.start,
        "end": claim.end,
        "checked": claim.checked,
        "signals": list(claim.signals),
        "query": query,
        "verdict": verdict,
        "conflict": conflict,
        "note": note,
        "evidence": [_evidence_json(s) for s in ordered],
    }


class ClaimChecker:
    def __init__(self, nli, retriever, thresholds=None, max_claims=None, budget_s=None):
        self.nli = nli
        self.retriever = retriever
        self.thresholds = thresholds or Thresholds()
        self.max_claims = config.MAX_CLAIMS if max_claims is None else max_claims
        self.budget_s = config.BUDGET_S if budget_s is None else budget_s

    def versions(self):
        return {
            "module": MODULE_VERSION,
            "nli_model": self.nli.name,
            "embedder": self.retriever.embedder.name,
            "thresholds": {
                "support": self.thresholds.support,
                "contradict": self.thresholds.contradict,
                "relevance": self.thresholds.relevance,
            },
            "top_passages": config.TOP_PASSAGES,
            "max_claims": self.max_claims,
            **switches(),
            # not one of switches(): it changes nothing for news articles, so the
            # FEVER run keys (eval_fever.pipeline_version) stay as they are
            "informal": config.INFORMAL,
        }

    def check_claim(self, text, deadline=None, informal=False):
        """Retrieve, score and decide one claim, as check() does for each
        extracted claim: (retrieval, scored, verdict, conflict). Raises
        BudgetExceeded when the deadline (time.monotonic()) has passed."""
        retrieval = (self.retriever.retrieve(text, deadline, informal=True) if informal
                     else self.retriever.retrieve(text, deadline))
        scored = score_evidence(self.nli, text, retrieval.evidence, self.thresholds)
        add_number_checks(text, scored)
        verdict, conflict = decide(scored)
        return retrieval, scored, verdict, conflict

    def check(self, text):
        """Extract, retrieve, score and decide. Raises EvidenceUnavailableError
        if every claim's retrieval failed."""
        started = time.perf_counter()
        deadline = time.monotonic() + self.budget_s
        extraction = extract_claims(text, self.max_claims)
        claims, warnings = [], []
        retrieved = failed = not_checked = 0

        for index, claim in enumerate(extraction.claims):
            try:
                retrieval, scored, verdict, conflict = self.check_claim(
                    claim.checked, deadline, informal=claim.informal)
            except BudgetExceeded:
                not_checked += 1
                claims.append(_claim_json(
                    index, claim, "", NOT_ENOUGH_EVIDENCE, False,
                    "Not checked: the time limit for one article was reached.", [],
                ))
                continue
            retrieved += 1
            failed += retrieval.failed
            for warning in retrieval.warnings:
                if warning not in warnings:
                    warnings.append(warning)
            note = _note(verdict, conflict, retrieval, scored)
            claims.append(_claim_json(index, claim, retrieval.query, verdict, conflict, note, scored))

        if retrieved and failed == retrieved:
            raise EvidenceUnavailableError(
                warnings[0].split(";")[0] + ". No evidence could be retrieved; try again later."
            )
        if not_checked:
            warnings.append(
                f"The time limit of {self.budget_s:g} s was reached: {not_checked} of "
                f"{len(extraction.claims)} claims were not checked."
            )

        counts = {v: sum(c["verdict"] == v for c in claims) for v in VERDICTS}
        return {
            "claims": claims,
            "summary": {
                "supported": counts[SUPPORTED],
                "contradicted": counts[CONTRADICTED],
                # claims cut off by the time limit are counted apart
                "not_enough_evidence": counts[NOT_ENOUGH_EVIDENCE] - not_checked,
                "conflicts": sum(c["conflict"] for c in claims),
                "claims_checked": retrieved,
                "not_checked": not_checked,
                "claims_found": extraction.candidates,
                "sentences": extraction.sentences,
                "skipped": extraction.skipped,
                # the text was conversational: claims taken out of personal frames
                "informal": extraction.informal,
            },
            "sources": self.retriever.sources,
            "warnings": warnings,
            "processing_ms": round((time.perf_counter() - started) * 1000, 1),
            "versions": self.versions(),
        }
