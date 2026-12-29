"""Independent recalibration study. Never use these NIH-specific parameters in the chest image GUI."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import Improved, metric
from fit_upgrade import R, dev, platt, save, sigmoid


def run(h):
    import duckdb

    e = np.load(h / "external.npz")
    seen = {hashlib.sha256(x.tobytes()).digest() for x in e["x"]}
    for a in list(np.load(R / "images128.npz").values()) + [np.load(R / "normal.npy")]:
        seen.update(hashlib.sha256(t.tobytes()).digest() for t in a)
    a = []
    labels = []
    ids = []
    rows = duckdb.read_parquet(str(h / "chestvalidation.parquet")).fetchall()
    assert len(rows) == 11219
    import io

    for path, y, pic in rows:
        if y[6] == 0 and sum(y) > 0:
            continue
        x = np.array(
            Image.open(io.BytesIO(pic["bytes"]))
            .convert("L")
            .resize((128, 128), Image.Resampling.LANCZOS)
        )
        key = hashlib.sha256(x.tobytes()).digest()
        if key in seen:
            continue
        seen.add(key)
        a.append(x)
        labels.append(y[6])
        ids.append(path)
    x = np.array(a)
    labels = np.array(labels)
    print("NIH validation", np.bincount(labels), flush=True)
    net = Improved(42, dev)
    v, _ = net.score(x)
    np.savez_compressed(R / "NIH_calibration.npz", scores=v, y=labels, ids=ids)
    # only the NIH validation labels enter the fit. A monotone calibration retains the ROC ordering.
    d = np.load(R / "42_NIH.npz")

    def logit(p):
        return np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1))

    reports = {}
    for j, model in enumerate(["SVM", "CNN"]):
        b = platt(logit(v[j]), labels)
        v2 = sigmoid(b[0] * logit(d["raw"][j]) + b[1])
        o = logit(d["ts"][j])
        c = net.info[model]["beta"]
        t = float(sigmoid(b[0] * (o - c[1]) / c[0] + b[1]))
        info = metric(d["labels"], v2, t)
        assert info["fp"] == read_report(model)["fp"] and info["fn"] == read_report(model)["fn"]
        info.update(
            fit_negative=int(sum(labels == 0)),
            fit_positive=int(sum(labels == 1)),
            beta=b,
            remapped_threshold=t,
        )
        reports[model] = info
    print(reports, flush=True)
    save("local_NIH.json", reports)


def read_report(k):
    return json.loads((R / "42_NIH.json").read_text())[k]


if __name__ == "__main__":
    run(Path(sys.argv[1]))
