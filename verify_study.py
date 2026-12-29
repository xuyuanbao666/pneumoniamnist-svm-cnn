"""Independent checks using only NumPy, from the saved per-image score files."""

import csv
import json
from pathlib import Path

import numpy as np

r = Path(__file__).resolve().parent / "upgrade"


def stats(y, p, t):
    pred = p >= t
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    bins = np.minimum((p * 10).astype(int), 9)
    c = np.unique(p, return_inverse=True)[1]
    n0 = np.bincount(c, weights=1 - y)
    n1 = np.bincount(c, weights=y)
    auc = (n1 * (n0.cumsum() - 0.5 * n0)).sum() / (n0.sum() * n1.sum())
    return dict(
        fp=fp,
        fn=fn,
        sens=1 - fn / sum(y),
        spec=1 - fp / sum(1 - y),
        acc=1 - (fp + fn) / len(y),
        auc=auc,
        brier=np.square(p - y).mean(),
        ece=np.abs(np.bincount(bins, weights=p - y)).sum() / len(y),
    )


def run(write=False):
    rows = []
    refs = {}
    split = np.load(r / "partitions.npz")
    assert np.array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(516))
    for seed in ["base", "42", "123", "2026"]:
        for ds in ["internal", "NIH"]:
            f = r / (seed + "_" + ds)
            sc = np.load(f.with_suffix(".npz"))
            report = json.loads(f.with_suffix(".json").read_text())
            y = sc["labels"].astype(int)
            ix = sc["ids"]
            assert len(np.unique(ix)) == len(y)
            if ds not in refs:
                refs[ds] = (ix, y)
            assert np.array_equal(refs[ds][0], ix) and np.array_equal(refs[ds][1], y)
            for j, k in enumerate(["SVM", "CNN"]):
                p = sc["prob"][j]
                t = sc["ts"][j]
                d = stats(y, p, t)
                a = report[k]
                for field, val in d.items():
                    assert abs(a[field] - val) < 1e-7, (seed, ds, k, field)
                for field in ["brier", "ece"]:
                    assert abs(stats(y, sc["raw"][j], t)[field] - a[field + "_before"]) < 1e-7
                flag = (abs(p - t) <= 0.05) | (sc["distance"] > report["review_cut"])
                assert report[k]["review"] == int(flag.sum())
                rows.append(dict(dataset=ds, run=seed, classifier=k, **a))
                if seed == "42" and ds == "NIH":
                    item = json.loads((r / "local_NIH.json").read_text())[k]
                    s = sc["raw"][j]
                    beta = item["beta"]
                    pr = 1 / (1 + np.exp(-(np.log(s / (1 - s)) * beta[0] + beta[1])))
                    for field, v in stats(y, pr, item["remapped_threshold"]).items():
                        assert abs(item[field] - v) < 1e-7, (field, v, item[field])
                    assert np.array_equal(pr >= item["remapped_threshold"], p >= t)
    if write:
        with open(r / "results_verified.csv", "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    else:
        with open(r / "results_verified.csv", encoding="utf-8-sig") as f:
            saved = list(csv.DictReader(f))
        assert len(rows) == len(saved)
        for expected, actual in zip(saved, rows):
            for k, v in actual.items():
                if isinstance(v, str):
                    assert v == expected[k]
                else:
                    assert abs(float(expected[k]) - v) < 1e-7
    print("verified", len(rows), "evaluations of the primary protocols plus two local calibrations")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="update results_verified.csv after a new run"
    )
    run(parser.parse_args().write)
