"""Download the LIAR dataset (Wang, 2017) from its author's page.

Run from backend/: python -m data.download_liar
Saves data/external/liar/ (git-ignored, ~3 MB): the zip, checked against
its SHA-256, and the train/valid/test TSV files and README taken from it.

LIAR's README allows use "for research purposes only" and says the original
sources keep the copyright, so the data is downloaded, never committed.
"""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
SHA256 = "611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7"
TARGET_DIR = Path(__file__).resolve().parent / "external" / "liar"
ZIP_PATH = TARGET_DIR / "liar_dataset.zip"
MEMBERS = ("train.tsv", "valid.tsv", "test.tsv", "README")


def sha256sum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(zip_path=ZIP_PATH, target_dir=TARGET_DIR):
    """Write the expected members only, under fixed names (no paths from the zip)."""
    with zipfile.ZipFile(zip_path) as archive:
        for name in MEMBERS:
            (target_dir / name).write_bytes(archive.read(name))


def main():
    if ZIP_PATH.exists() and sha256sum(ZIP_PATH) == SHA256:
        print(f"Already downloaded: {ZIP_PATH}")
    else:
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        partial = ZIP_PATH.with_suffix(".part")
        print(f"Downloading {URL}\n -> {ZIP_PATH}")
        urllib.request.urlretrieve(URL, partial)

        actual = sha256sum(partial)
        if actual != SHA256:
            partial.unlink()
            sys.exit(f"Checksum mismatch: expected {SHA256}, got {actual}")
        partial.replace(ZIP_PATH)
        print("Checksum OK.")

    extract()
    print(f"Extracted {', '.join(MEMBERS)} to {TARGET_DIR}")


if __name__ == "__main__":
    main()
