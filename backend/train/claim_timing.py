"""Time the claim check per article on the GPU and the CPU.

Run from backend/ (needs requirements-dl.txt and python -m data.download_claim_models,
with --xsmall and --large to include the small and the large NLI model):

    python -m train.claim_timing        # -> ml_models/claim_timing.json

Three example articles, one Reuters (True.csv), one from Fake.csv and one from
WELFake's non-ISOT part if it is downloaded (random_state=42, at least 1,500
characters). The first pass sends the Wikipedia requests (into an empty
cache in a temporary folder, so earlier runs do not hide them), paced to
Wikimedia's rate limit, which depends on contact details in the User-Agent
(config.WIKIPEDIA_INTERVAL_S); it is dominated by that pacing. The timed
passes then read the same evidence from that cache, so they measure the
models and the article's text processing only, for each NLI model on each
device. Wikipedia changes, so a later first pass can find other evidence.
"""

import json
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from app.services.claims import config
from app.services.claims.cache import DiskCache
from app.services.claims.nli import Embedder, NliModel, describe
from app.services.claims.retrieve import Retriever
from app.services.claims.verify import ClaimChecker
from train.common import MODELS_DIR

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RESULTS_PATH = MODELS_DIR / "claim_timing.json"
MIN_CHARACTERS = 1500
SEED = 42


def example_articles():
    sources = [("ISOT True.csv (Reuters)", DATA_DIR / "True.csv"), ("ISOT Fake.csv", DATA_DIR / "Fake.csv")]
    welfake = DATA_DIR / "external" / "WELFake_Dataset.csv"
    if welfake.exists():
        sources.append(("WELFake", welfake))
    articles = []
    for name, path in sources:
        frame = pd.read_csv(path).dropna(subset=["text"])
        frame = frame[frame["text"].str.len() >= MIN_CHARACTERS]
        row = frame.sample(1, random_state=SEED).iloc[0]
        articles.append({"source": name, "title": str(row["title"]), "text": str(row["text"])})
    return articles


def run(checker, articles):
    times, results = [], []
    for article in articles:
        started = time.perf_counter()
        result = checker.check(article["text"])
        times.append(round((time.perf_counter() - started) * 1000, 1))
        results.append(result)
    return times, results


def summary(times):
    return {"ms": times, "mean_ms": round(statistics.mean(times), 1), "max_ms": max(times)}


def main():
    import torch

    articles = example_articles()
    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    nli_dirs = [MODELS_DIR / name for name in ("nli", "nli_xsmall", "nli_large")
                if (MODELS_DIR / name / "config.json").exists()]
    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "articles": [],
        "settings": {
            "max_claims": config.MAX_CLAIMS, "top_passages": config.TOP_PASSAGES,
            "top_pages": config.TOP_PAGES, "passages_per_page": config.MAX_PASSAGES_PER_PAGE,
            "wikipedia_interval_s": config.WIKIPEDIA_INTERVAL_S,
            "user_agent_has_contact": config.USER_AGENT_HAS_CONTACT,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "first_pass": None,
        "runs": [],
    }

    with tempfile.TemporaryDirectory() as folder:
        cache = DiskCache(folder, max_age_days=1)
        for device in devices:
            embedder = Embedder.load(device=device)
            retriever = Retriever(embedder, cache=cache)
            for nli_dir in nli_dirs:
                nli = NliModel.load(nli_dir, device=device)
                # No time limit: the first pass waits for every paced request.
                checker = ClaimChecker(nli, retriever, budget_s=3600)
                if report["first_pass"] is None:
                    times, results = run(checker, articles)
                    report["first_pass"] = {"device": device, "nli_model": describe(nli_dir), **summary(times)}
                    for article, result in zip(articles, results):
                        report["articles"].append({
                            "source": article["source"],
                            "title": article["title"],
                            "characters": len(article["text"]),
                            "claims_checked": result["summary"]["claims_checked"],
                            "warnings": result["warnings"],
                        })
                checker.check(articles[0]["text"])  # warm-up: CUDA kernels, caches
                times, results = run(checker, articles)
                report["runs"].append({
                    "device": device,
                    "nli_model": describe(nli_dir),
                    **summary(times),
                    "verdicts": [
                        {k: r["summary"][k] for k in ("supported", "contradicted", "not_enough_evidence")}
                        for r in results
                    ],
                })
                print(report["runs"][-1])
                del nli, checker
                if device == "cuda":
                    torch.cuda.empty_cache()

    RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
