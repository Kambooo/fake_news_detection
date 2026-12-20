"""Settings of the claim check, from the environment (backend/.env) or defaults.

Every number here can change a verdict, so each one is written down here and
returned with every result (see verify.ClaimChecker.versions). The support
and contradiction thresholds, the search and the number check's mode were
chosen on FEVER paper_dev (train/eval_fever.py, ml_models/fever_eval.json);
the relevance threshold stays at version 1.0's 0.5 (see T_RELEVANCE).
"""

import os
import re

from app.config import BASE_DIR, MODELS_DIR


def _flag(name, default):
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", "off", ""}


def _float(name, default):
    return float(os.getenv(name, default))


def _int(name, default):
    return int(os.getenv(name, default))


# Off: the module is not loaded and /verify-claims returns 503. The tests
# switch it off, so a machine with the NLI model does not load it for every run.
ENABLED = _flag("CLAIM_CHECK_ENABLED", "1")

# --- Claim extraction (extract.py) ---
MAX_CLAIMS = _int("CLAIM_MAX_CLAIMS", "8")
MIN_CLAIM_WORDS = 6  # per sentence
MIN_CONTENT_WORDS = 4  # per reported content: "Germany borders France, X said" is 3
MAX_CLAIM_WORDS = 60  # longer "sentences" are usually several run together
# Clean-up of the checked text (module version 1.1, extract.py): datelines
# written with a hyphen or after a headline, findings ("X found that Y"),
# attributions followed by a clause ("Y, X said, adding that...") and framing
# before a colon ("BREAKING: Y") are left out of the claim checked.
CLEANUP = _flag("CLAIM_CLEANUP", "1")
# Conversational text (extract.judge_informal, retrieve.query_terms): when
# services/text_profile.py calls the whole text conversational, a personal
# frame ("my cousin told me that Y", "I heard that Y"), fillers ("ok so",
# "apparently") and a personal aside at the end are left out of the claim, and
# a claim without capitalised names is searched by its content words, not by
# its year alone. News articles are not affected, so every evaluation result
# of module version 1.1 holds (checked offline on all evaluation inputs).
INFORMAL = _flag("CLAIM_INFORMAL", "1")

# --- Evidence retrieval (retrieve.py) ---
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_PAGE_URL = "https://en.wikipedia.org/wiki/"
FACTCHECK_API = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
FACTCHECK_API_KEY = os.getenv("FACTCHECK_API_KEY", "").strip()
# Wikimedia asks API clients for a User-Agent with contact details, e.g.
# "ClaimCheck/0.1 (https://example.org/about; me@example.org) httpx/0.29".
# The default names the software only, with no personal details; set
# CLAIM_CHECK_USER_AGENT to add a contact (an e-mail address or a URL).
USER_AGENT = os.getenv(
    "CLAIM_CHECK_USER_AGENT",
    "ClaimCheckPrototype/0.1 (fake news detection research prototype)",
).strip()
USER_AGENT_HAS_CONTACT = bool(re.search(r"@|https?://", USER_AGENT))
# Wikimedia's API rate limits (new in 2026; mediawiki.org/wiki/Wikimedia_APIs/Rate_limits):
# 200 requests per minute for an anonymous client whose User-Agent has contact
# details, 10 per minute without. Requests are paced to stay under them.
WIKIPEDIA_INTERVAL_S = _float(
    "CLAIM_WIKIPEDIA_INTERVAL_S", "0.35" if USER_AGENT_HAS_CONTACT else "6.5"
)
RETRY_AFTER_DEFAULT_S = 5  # after HTTP 429/503 without a Retry-After header
RETRY_AFTER_MAX_S = 60
TOP_PAGES = 3  # Wikipedia pages per claim: their introductions, and one page in full
# How the Wikipedia search is built (retrieve.py). "terms" (as in module
# version 1.0): every name and year of the claim in one search, the first
# result read in full. "subject" (version 1.1) adds three things: shouted
# words ("FINALLY") are not names; when the claim opens with a name ("Mount
# Everest is...") and no page found has it as its title, that name is searched
# alone; and the page read in full is the one titled with that name (or
# another of the claim's names), not simply the first result. On 300 claims of
# FEVER paper_dev it found a page of the gold evidence more often (77.0%
# against 69.5%), but its macro-F1 was only 0.4 points higher (95% interval
# -2.2 to 3.3), less than the 1 point set in advance to pay for its extra
# searches (1.17 against 0.99 a claim), so "terms" stays the default
# (ml_models/fever_eval.json, train/eval_fever.py).
SEARCH = os.getenv("CLAIM_SEARCH", "terms").strip().lower()
if SEARCH not in ("subject", "terms"):
    raise ValueError(f"CLAIM_SEARCH must be 'subject' or 'terms', not {SEARCH!r}")
# "subject" search: an all-capital word of this many letters or more is
# emphasis ("FINALLY", "SHOCKING"), not a name; acronyms are mostly shorter
# (NASA, NATO, FBI, EU).
SHOUTED_MIN_LETTERS = 5
PASSAGE_SENTENCES = 3  # sentences per evidence passage
MAX_PASSAGES_PER_PAGE = 40  # most keyword overlap first, before embedding
TOP_PASSAGES = _int("CLAIM_TOP_PASSAGES", "5")  # passages scored by the NLI model
TIMEOUT_S = _float("CLAIM_RETRIEVAL_TIMEOUT_S", "10")  # per HTTP call
BUDGET_S = _float("CLAIM_CHECK_BUDGET_S", "90")  # whole article; later claims are skipped
FACTCHECK_INTERVAL_S = 0.1  # requests to one service are made one at a time
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_MAX_AGE_DAYS = _float("CLAIM_CACHE_MAX_AGE_DAYS", "30")  # older entries are refetched

# --- Models (nli.py) ---
NLI_DIR = MODELS_DIR / os.getenv("CLAIM_NLI_DIR", "nli")
EMBEDDER_DIR = MODELS_DIR / "embedder"
DEVICE = os.getenv("CLAIM_DEVICE", "auto")  # auto, cpu or cuda
NLI_MAX_LENGTH = 512  # tokens of passage + claim
NLI_BATCH_SIZE = 16

# --- Decision rule (verify.py) ---
# T_SUPPORT and T_CONTRADICT were chosen on 300 claims of FEVER paper_dev
# (train/eval_fever.py --part tune: the best macro-F1 over a grid, ties to
# fewer wrong CONTRADICTED, then to version 1.0's 0.5, 0.7 and 0.5;
# ml_models/fever_eval.json, "tuning"). The grid's relevance threshold, 0.4,
# is overridden below. With 0.8, 0.9 and 0.5, dev macro-F1 is 0.638 (version
# 1.0: 0.609; measured where it was chosen, so optimistic) and test 0.594
# (version 1.0: 0.585; "override").
T_SUPPORT = _float("CLAIM_T_SUPPORT", "0.8")
# Stricter: a wrong "contradicted" is the more harmful mistake.
T_CONTRADICT = _float("CLAIM_T_CONTRADICT", "0.9")
# Cosine similarity (all-MiniLM-L6-v2) between the claim and a passage below
# which the passage may not decide a verdict. NLI models often call a passage
# on the same topic, but about another year or figure, a contradiction.
# Version 1.0 used 0.5, set by hand from 12 hand-written claims about
# well-known facts (live Wikipedia, 16 December 2026): every passage that
# decided a verdict correctly had a similarity of 0.59 or more, while passages
# from an unrelated page (the 1996 Everest disaster, for "Mount Everest is the
# highest mountain in Africa") scored 0.41-0.48 and were called
# contradictions. Passages from the right page about another event (0.61-0.74)
# cannot be told apart this way; the conflict rule in verify.py turns them
# into NOT_ENOUGH_EVIDENCE.
# The FEVER grid chose 0.4 (dev macro-F1 0.643 against 0.638; test 0.620
# against 0.594), but 0.4 let wrong verdicts through on claims that Wikipedia
# does not cover: 7 of 40 claims about a fictional town got one (0.5: 1),
# mostly on passages with a similarity of 0.44-0.50. A wrong verdict shown to
# a user is the worse mistake, so 0.5 was kept (decided 19 December 2026,
# after FEVER test had been replayed with both; fever_eval.json, "override").
T_RELEVANCE = _float("CLAIM_T_RELEVANCE", "0.5")
# The number check (module version 1.1, numbers.py): a passage about the
# claim's subject that gives another value of the same quantity. "decide": a
# relevant passage with such a value counts as contradicting evidence; "show":
# the values are shown with the passage and decide nothing; "off". The rule
# set in advance let it decide only if, on 300 claims of FEVER paper_dev, it
# fired on at least 10 claims and at least 80% of them were REFUTES claims. It
# fired on 4 (3 REFUTES), so it only shows (ml_models/fever_eval.json).
NUMBER_CHECK = os.getenv("CLAIM_NUMBER_CHECK", "show").strip().lower()
if NUMBER_CHECK not in ("decide", "show", "off"):
    raise ValueError(f"CLAIM_NUMBER_CHECK must be 'decide', 'show' or 'off', not {NUMBER_CHECK!r}")
