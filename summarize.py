"""Verify all per-image predictions and compute paired exact tests and sample SD."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from train import RATIOS, SEEDS, m, metrics, save, subset


def paired(y, s, c):
    a, b = (s >= 0.5) == y, (c >= 0.5) == y
    i = int(sum(a & ~b))
    j = int(sum(b & ~a))
    n = i + j
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(i, j) + 1)) / 2**n)
    return dict(both=int(sum(a & b)), svm_only=i, cnn_only=j, wrong=int(sum(~a & ~b)), p=p)


def summarize(out):
    files = sorted(out.glob("*_*_*.json"))
    data = [json.loads(p.read_text("utf8")) for p in files]
    split = np.load(out / "split.npz")
    ix = split["test"]
    y = split["test_y"][ix]
    xv, yv = np.load(m.DATA_PATH)["train_labels"].ravel()[split["train"]], split["val_y"]
    rows = []
    bykey = {}
    pairs = {}
    summary = {}
    for item, f in zip(data, files):
        key = f.stem
        z = np.load(f.with_suffix(".npz"))
        assert np.array_equal(
            z["train_ids"], split["train"][subset(xv, item["seed"], item["ratio"])]
        )
        vs = m.threshold_sweep(yv, z["val"])
        for k, t in item["thresholds"].items():
            expected = {"default": 0.5, "youden": vs["youden_tau"], "high": vs["high_sens_tau"]}[k]
            assert abs(t - expected) < 1e-6
            mm = metrics(y, z["test"][ix], t)
            assert item["test"][k] == mm
            tn, fp, fn, tp = np.ravel(mm.pop("confusion_matrix"))
            rows.append(
                dict(
                    run=key,
                    policy=k,
                    t=t,
                    tn=tn,
                    fp=fp,
                    fn=fn,
                    tp=tp,
                    **mm,
                    train_s=item["train_s"],
                )
            )
        bykey[key] = item
    for r in RATIOS:
        for name in ["SVM", "Full"]:
            items = [bykey[f"{name}_{r}_{seed}"] for seed in SEEDS]
            group = {}
            for k in ["default", "high", "youden"]:
                vals = [i["test"][k] for i in items]
                group[k] = {}
                for metric in [s for s in vals[0] if s != "confusion_matrix"] + [
                    "train_s",
                    "val_auc",
                    "official_accuracy",
                    "fp",
                    "fn",
                ]:
                    if metric == "official_accuracy":
                        a = [v["official"]["accuracy"] for v in items]
                    elif metric in ("fp", "fn"):
                        a = [
                            v["confusion_matrix"][int(metric == "fn")][int(metric == "fp")]
                            for v in vals
                        ]
                    else:
                        a = [
                            v[metric] for v in (items if metric in ["train_s", "val_auc"] else vals)
                        ]
                    group[k][metric] = [float(np.mean(a)), float(np.std(a, ddof=1))]
            summary[f"{name}_{r}"] = group
    for seed in SEEDS:
        s, c = [np.load(out / f"{n}_100_{seed}.npz")["test"][ix] for n in ("SVM", "Full")]
        pairs[str(seed)] = {
            key: paired(y[k], s[k], c[k])
            for key, k in [("all", y >= 0), ("normal", y == 0), ("pneumonia", y == 1)]
        }
    assert len(data) == 36
    save(out / "summary.json", dict(mean_sample_sd=summary, paired=pairs))
    with open(out / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", len(rows), "records for", len(data), "runs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "rerun")
    summarize(p.parse_args().out)
