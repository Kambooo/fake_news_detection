"""Download what the claim check needs, pinned to fixed revisions.

Run from backend/ (needs requirements-dl.txt):

    python -m data.download_claim_models            # NLI model + embedder + punkt_tab
    python -m data.download_claim_models --xsmall   # also the small NLI model (Phase 4)
    python -m data.download_claim_models --large    # also the large NLI model (870 MB)

- ml_models/nli/: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (MIT, 369 MB;
  trained on MultiNLI, FEVER-NLI and ANLI)
- ml_models/embedder/: sentence-transformers/all-MiniLM-L6-v2 (Apache 2.0, 91 MB)
- ml_models/nli_xsmall/ (--xsmall): cross-encoder/nli-deberta-v3-xsmall
  (Apache 2.0, 283 MB; trained on SNLI and MultiNLI only, so it never saw FEVER)
- ml_models/nli_large/ (--large): MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
  (MIT, 870 MB; trained on MultiNLI, FEVER-NLI, ANLI, LingNLI and WANLI)
- NLTK's punkt_tab sentence data (a few MB)

The folders are git- and docker-ignored, like ml_models/distilbert/. Only the
safetensors weights, the config and the tokenizer files are fetched, without
any stored Hugging Face token (public models). Each folder gets a source.json
with the repository, revision and licence, which the API reports.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ML_MODELS = Path(__file__).resolve().parents[1] / "ml_models"

MODELS = {
    "nli": {
        "repo": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "revision": "6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
        "license": "MIT",
        "trained_on": "MultiNLI, FEVER-NLI, ANLI",
    },
    "embedder": {
        "repo": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "license": "Apache-2.0",
    },
    "nli_xsmall": {
        "repo": "cross-encoder/nli-deberta-v3-xsmall",
        "revision": "a150876415327c80daeff35ca6f68f5ed8cf5c24",
        "license": "Apache-2.0",
        "trained_on": "SNLI, MultiNLI",
    },
    "nli_large": {
        "repo": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "revision": "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
        "license": "MIT",
        "trained_on": "MultiNLI, FEVER-NLI, ANLI, LingNLI, WANLI",
    },
}
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
]


def download(folder, spec):
    from huggingface_hub import snapshot_download

    target = ML_MODELS / folder
    source_file = target / "source.json"
    if source_file.exists():
        source = json.loads(source_file.read_text(encoding="utf-8"))
        if source.get("revision") == spec["revision"]:
            print(f"Already downloaded: {target}")
            return
    print(f"Downloading {spec['repo']}@{spec['revision'][:7]} ({spec['license']})\n -> {target}")
    snapshot_download(
        repo_id=spec["repo"],
        revision=spec["revision"],
        local_dir=target,
        allow_patterns=FILES,
        token=False,  # public models: never send a stored token
    )
    source = {**spec, "downloaded": datetime.now(UTC).isoformat(timespec="seconds")}
    source_file.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xsmall", action="store_true", help="also the small NLI model")
    parser.add_argument("--large", action="store_true", help="also the large NLI model (870 MB)")
    args = parser.parse_args()
    try:
        import huggingface_hub  # noqa: F401  (comes with transformers)
    except ImportError:
        sys.exit("Install the optional packages first: pip install -r requirements-dl.txt")

    import nltk

    nltk.download("punkt_tab", quiet=True)
    extra = (("nli_xsmall",) if args.xsmall else ()) + (("nli_large",) if args.large else ())
    for folder in ("nli", "embedder") + extra:
        download(folder, MODELS[folder])
    print("Done. Restart the API to load the claim check.")


if __name__ == "__main__":
    main()
