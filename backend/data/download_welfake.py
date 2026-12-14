"""Download the WELFake dataset (Verma et al., 2021; CC BY 4.0) from Zenodo.

Run from backend/: python -m data.download_welfake
Saves data/external/WELFake_Dataset.csv (git-ignored, ~245 MB) and checks
the MD5 published by Zenodo.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/4561253/files/WELFake_Dataset.csv/content"
MD5 = "73c9675a4b3d09f86a6933d0b8d7d908"
TARGET = Path(__file__).resolve().parent / "external" / "WELFake_Dataset.csv"


def md5sum(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if TARGET.exists() and md5sum(TARGET) == MD5:
        print(f"Already downloaded: {TARGET}")
        return

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    partial = TARGET.with_suffix(".part")
    print(f"Downloading {URL}\n -> {TARGET}")
    urllib.request.urlretrieve(URL, partial)

    actual = md5sum(partial)
    if actual != MD5:
        partial.unlink()
        sys.exit(f"Checksum mismatch: expected {MD5}, got {actual}")

    partial.replace(TARGET)
    print("Done, checksum OK.")


if __name__ == "__main__":
    main()
