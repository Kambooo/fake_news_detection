"""Claim checking: a second signal, separate from the style models.

It checks an article's factual claims against outside evidence (Wikipedia,
and published fact-checks if a Google Fact Check Tools key is set) with a
natural language inference model, and answers per claim SUPPORTED,
CONTRADICTED or NOT_ENOUGH_EVIDENCE. Pipeline: extract.py (claims) ->
retrieve.py (evidence) -> nli.py (models) -> verify.py (decision rule).

Like DistilBERT it is optional: it needs PyTorch, transformers, the two
downloaded models and NLTK's punkt_tab data. load() runs once at startup and
records why the module is unavailable instead of failing; /health reports
status() under its own key, and /verify-claims returns 503 while it is off.
"""

import importlib.util
import logging

from app.services.claims import config

logger = logging.getLogger(__name__)

_state = {"checker": None, "reason": "not loaded"}
_NO_TORCH = "PyTorch and transformers are not installed (pip install -r requirements-dl.txt)"


class ClaimCheckUnavailableError(RuntimeError):
    pass


def set_checker(checker, reason=None):
    """Install a checker (tests inject fakes), or None with the reason."""
    _state["checker"] = checker
    _state["reason"] = None if checker is not None else (reason or "not loaded")


def load():
    """Load the models and build the checker; never raises."""
    if not config.ENABLED:
        set_checker(None, "switched off (CLAIM_CHECK_ENABLED=0)")
        return
    if not all(importlib.util.find_spec(name) for name in ("torch", "transformers")):
        set_checker(None, _NO_TORCH)
        return
    try:
        from app.services.claims.extract import sentence_tokenizer
        from app.services.claims.nli import Embedder, NliModel
        from app.services.claims.retrieve import Retriever
        from app.services.claims.verify import ClaimChecker

        sentence_tokenizer()
        checker = ClaimChecker(NliModel.load(), Retriever(Embedder.load()))
    except LookupError:
        set_checker(None, "NLTK sentence data missing (python -m nltk.downloader punkt_tab)")
    except ImportError:
        set_checker(None, _NO_TORCH)
    except FileNotFoundError as exc:
        set_checker(None, str(exc))
    except Exception as exc:  # broken weights must not stop the API
        logger.error("Could not load the claim check: %s", exc)
        set_checker(None, f"{type(exc).__name__}: {exc}")
    else:
        set_checker(checker)


def get_checker():
    checker = _state["checker"]
    if checker is None:
        raise ClaimCheckUnavailableError(f"Claim checking is unavailable: {_state['reason']}.")
    return checker


def status():
    """The /health entry: never part of models_loaded or model_errors."""
    checker = _state["checker"]
    if checker is None:
        return {"available": False, "reason": _state["reason"], "nli_model": None,
                "embedder": None, "sources": None}
    return {
        "available": True,
        "reason": None,
        "nli_model": checker.nli.name,
        "embedder": checker.retriever.embedder.name,
        "sources": checker.retriever.sources,
    }
