"""Fetch the external study files using a fixed source and hash manifest."""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(dest, url, checksum):
    """Only place a download at its final name after the SHA-256 check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha(dest) != checksum:
            raise ValueError(f"Hash mismatch in {dest}. Preserve or move it before retrying.")
        print("Verified", dest.name)
        return
    print("Fetching", dest.name, flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "pneumoniamnist-svm-cnn/1.0"})
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".partial") as out:
            partial = Path(out.name)
        try:
            with urllib.request.urlopen(request, timeout=180) as r, partial.open("wb") as out:
                shutil.copyfileobj(r, out, 1024 * 1024)
            if sha(partial) != checksum:
                raise ValueError(f"Unexpected SHA-256 for {dest.name}; download discarded.")
            partial.replace(dest)
            return
        except OSError as e:
            if attempt == 2 or (
                isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404)
            ):
                raise
            time.sleep(2**attempt)
        finally:
            partial.unlink(missing_ok=True)


def fetch_manifest(directory, pediatric_only=False):
    records = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf8"))
    for name, checksum, url in records:
        if pediatric_only and not name.startswith("pneumonia"):
            continue
        if not url.startswith("https://huggingface.co/") or not (
            directory / name
        ).resolve().is_relative_to(directory.resolve()):
            raise ValueError("Untrusted manifest entry.")
        fetch(directory / name, url, checksum)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--pediatric-only", action="store_true")
    args = p.parse_args()
    fetch_manifest(args.directory, args.pediatric_only)
