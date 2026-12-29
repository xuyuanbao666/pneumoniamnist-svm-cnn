"""Fetch only public checkpoints and benchmark inputs. Never upload local images."""

import argparse
import json
import sys
from pathlib import Path

from fetch_study_data import fetch, fetch_manifest

ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/xuyuanbao666/pneumoniamnist-svm-cnn/releases/download/v1.0.0/"
ORIGINAL = "https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1"
DATA_HASH = "97c5a52c65a74f6c5b77a3d8b3bb8aba58276d5a1aaa3b0340d079e54f8e9756"
WEIGHTS = {
    "results/Full.pt": "fa37419c8c072dbf5b3a52f2fa94f796432e714090bc191d9243cdf649a5cf9e",
    "results/SVM.pt": "7e06c2dfea1117075965c20d6140b7add416e0744090a24fd5265eaf12ef4ab3",
    "upgrade/42_CNN.pt": "186432b98caa7735d4966a77bfce6c309a1e4838cd0b6a1b6a77cd7e81821024",
    "upgrade/42_SVM.pt": "a762a8c200a649cf9e9931b016f0a4f6c3461d08cebec36035ac3f708f7ec3ef",
}


def fetch_weights(local=None):
    for name, digest in WEIGHTS.items():
        dest = ROOT / name
        source = RELEASE + dest.name if not local else (local / dest.name).resolve().as_uri()
        fetch(dest, source, digest)


def prepare_demo(cache):
    import numpy as np

    from evaluate import descriptor, dist, partition
    from prepare import convert_pediatric

    data = ROOT / "upgrade" / "images128.npz"
    if not data.exists():
        fetch_manifest(cache, pediatric_only=True)
        convert_pediatric(cache)
    # Compute the appearance reference locally, not from the user's uploads.
    split = np.load(ROOT / "results" / "split.npz", allow_pickle=False)
    with np.load(data, allow_pickle=False) as arrays:
        bank = descriptor(arrays["train"][split["train"]])
        hold = dist(arrays["val"][split["val"]][partition()[2]], bank)
    limit = float(np.quantile(hold, 0.95, method="higher"))
    expected = json.loads((ROOT / "upgrade/42_internal.json").read_text(encoding="utf8"))[
        "review_cut"
    ]
    if abs(limit - expected) > 1e-4:
        raise ValueError("Unexpected appearance threshold. Check the input versions.")
    np.savez_compressed(ROOT / "upgrade" / "review.npz", bank=bank, limit=limit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "data" / "public",
        help="public Parquet download directory",
    )
    p.add_argument(
        "--weights-dir", type=Path, help="use an already downloaded folder of the four .pt files"
    )
    p.add_argument("--weights-only", action="store_true")
    p.add_argument(
        "--skip-64",
        action="store_true",
        help="skip Zenodo; replay stored baseline predictions on test cases",
    )
    p.add_argument("--original", type=Path, help="use an existing pneumoniamnist_64.npz")
    a = p.parse_args()
    fetch_weights(a.weights_dir)
    if a.weights_only:
        return
    if not a.skip_64:
        try:
            fetch(
                ROOT / "data" / "pneumoniamnist_64.npz",
                a.original.resolve().as_uri() if a.original else ORIGINAL,
                DATA_HASH,
            )
        except OSError as err:
            if a.original:
                raise
            print("Optional original data unavailable:", err, file=sys.stderr)
            print("Baseline test scores will use replay mode. See README.md.", file=sys.stderr)
    prepare_demo(a.cache)
    print("Ready. Start the local interface with: python demo.py --live")


if __name__ == "__main__":
    main()
