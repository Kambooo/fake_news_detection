"""Download FEVER's labelled development claims and the text of their gold evidence.

Run from backend/: python -m data.download_fever
Saves data/external/fever/ (git-ignored, about 17 MB), each file checked
against its SHA-256:

- paper_dev.jsonl, paper_test.jsonl (fever.ai): the two halves of FEVER's
  shared-task development set, 9,999 claims each, labelled SUPPORTS, REFUTES
  or NOT ENOUGH INFO, with the gold evidence as page titles and sentence
  numbers of the June 2017 Wikipedia dump (Thorne et al., 2018). The claim
  check is tuned on a sample of paper_dev and reported on a sample of
  paper_test (train/eval_fever.py).
- gold_valid.jsonl, gold_test.jsonl (copenlu/fever_gold_evidence on Hugging
  Face, pinned revision): FEVER claims with the text of their gold evidence
  sentences, for the NLI step alone. Its evidence for NOT ENOUGH INFO claims
  was retrieved by a system, not annotated, so it is not used.

Licences: the FEVER annotations are under the licence terms of the Wikipedia
pages they come from, else CC BY-SA 3.0 (fever.ai/download/fever/license.html);
the Hugging Face card lists cc-by-sa-3.0 and gpl-3.0. The files are used for
evaluation only, never committed, and nothing is trained on them.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

TARGET_DIR = Path(__file__).resolve().parent / "external" / "fever"
GOLD_REPO = "https://huggingface.co/datasets/copenlu/fever_gold_evidence/resolve/"
GOLD_REVISION = "a6b8d891d393e97a4efac791afffb2d7de5e57c6"
MAX_BYTES = 50_000_000  # every file is a few MB; anything larger is not what we expect

FILES = {
    "paper_dev.jsonl": ("https://fever.ai/download/fever/paper_dev.jsonl",
                        "41158707810008747946bf23471e82df53e77a513524b9e3ec1c2e674ef5ef8c"),
    "paper_test.jsonl": ("https://fever.ai/download/fever/paper_test.jsonl",
                         "fb7b0280a0adc2302bbb29bfb7af37274fa585de3171bcf908f180642d11d88e"),
    "gold_valid.jsonl": (f"{GOLD_REPO}{GOLD_REVISION}/valid.jsonl",
                         "5da0ccc0ccf77f974611de13f8aac6f78c6bba6293912835099eb6029baa85d9"),
    "gold_test.jsonl": (f"{GOLD_REPO}{GOLD_REVISION}/test.jsonl",
                        "3f4c9a9c6919f9a08af2ad2bcb9cc2be77a656169d93ff69a68fbd750c677b9e"),
}


def sha256sum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, target, expected):
    if target.exists() and expected and sha256sum(target) == expected:
        print(f"Already downloaded: {target.name}")
        return
    partial = target.with_suffix(".part")
    print(f"Downloading {url}\n -> {target}")
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
        size = int(response.headers.get("Content-Length") or 0)
        if size > MAX_BYTES:
            sys.exit(f"{target.name} is {size} bytes, more than expected; not downloaded")
        while chunk := response.read(1 << 20):
            out.write(chunk)
            if out.tell() > MAX_BYTES:
                break
    if partial.stat().st_size > MAX_BYTES:
        partial.unlink()
        sys.exit(f"{target.name} is larger than expected; not downloaded")
    actual = sha256sum(partial)
    if expected and actual != expected:
        partial.unlink()
        sys.exit(f"Checksum mismatch for {target.name}: expected {expected}, got {actual}")
    partial.replace(target)
    print(f"  {target.stat().st_size} bytes, sha256 {actual}{' (OK)' if expected else ' (not pinned)'}")


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        fetch(url, TARGET_DIR / name, expected)
    print(f"Done: {TARGET_DIR}")


if __name__ == "__main__":
    main()
