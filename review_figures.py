"""Recompute figure data from the frozen 36 runs and regenerate eight Grad-CAM examples with the two deployed models."""

import hashlib
import json

import numpy as np
import torch
from PIL import Image

import models as m
from predict import ROOT, Pair

torch.set_num_threads(4)
dst = ROOT / "figure_data"
dst.mkdir(exist_ok=True)
r = ROOT / "results"
db = np.load(m.DATA_PATH)
sp = np.load(r / "split.npz")
ix = sp["test"]
y = sp["test_y"][ix]
vy = sp["val_y"]
assert len(y) == 621
raw = []
for k in ["train", "val", "test"]:
    count = np.bincount(db[k + "_labels"].reshape(-1))
    raw.append([*map(int, count), int(count.sum())])
print("raw", raw)
p = Pair()
samples = [0, 134, 3, 28, 1, 83, 571, 88]
cases = {}
for j in samples:
    im = db["test_images"][j]
    a = im.astype("float32") / 255
    scores, _, cam = p.explain(a)
    for z, name in enumerate(["SVM", "Full"]):
        old = np.load(r / (name + "_100_42.npz"))["test"][j]
        assert abs(scores[z] - old) < 0.0006 and (old >= 0.5) == (scores[z] >= 0.5)
    assert j in ix
    cases[j] = dict(label=int(sp["test_y"][j]), svm=scores[0], cnn=scores[1])
    print(j, cases[j])
    k = np.rint(cam * 255) / 255
    palette = np.array([[45, 81, 155], [33, 204, 203], [255, 233, 104], [238, 66, 42]])
    rgb = np.stack([np.interp(k, [0, 1 / 3, 2 / 3, 1], ch) for ch in palette.T], -1)
    alpha = (0.68 * (0.08 + 0.92 * np.sqrt(k)))[:, :, None]
    Image.fromarray(np.rint((1 - alpha) * im[:, :, None] + alpha * rgb).astype("uint8")).save(
        dst / f"cam{j}.png"
    )
    np.save(dst / f"cam{j}.npy", cam)
d = {
    "cases": cases,
    "torch": str(torch.__version__),
    "raw": raw,
    "sha256": {},
    "models": {},
    "curves": {},
}
for name in ["SVM", "Full"]:
    d["sha256"][name] = hashlib.sha256((r / (name + ".pt")).read_bytes()).hexdigest()
    e = json.loads((r / (name + "_100_42.json")).read_text())
    s = np.load(r / (name + "_100_42.npz"))
    test = s["test"][ix]
    val = s["val"]
    thresholds = m.threshold_sweep(vy, val)
    roc = m.compute_roc_pr(y, test)
    assert abs(roc["auc_roc"] - e["test"]["default"]["auc_roc"]) < 1e-7
    x, yroc = roc["fpr"], roc["tpr"]
    keep = np.r_[
        True, (np.diff(x)[:-1] * np.diff(yroc)[1:] != np.diff(yroc)[:-1] * np.diff(x)[1:]), True
    ]
    assert abs(np.trapezoid(yroc[keep], x[keep]) - roc["auc_roc"]) < 1e-7
    d["curves"][name] = dict(
        x=x[keep].tolist(),
        y=yroc[keep].tolist(),
        **{k: thresholds[k].tolist() for k in ["taus", "sens", "spec"]},
    )
    assert round(thresholds["youden_tau"], 2) == e["thresholds"]["youden"]
    assert round(thresholds["high_sens_tau"], 2) == e["thresholds"]["high"]
    sums = {}
    for sd in [42, 123, 2026]:
        b = np.load(r / f"{name}_100_{sd}.npz")
        mt = m.compute_binary_metrics(y, b["test"][ix])
        for key in [
            "accuracy",
            "auc_roc",
            "average_precision",
            "sensitivity",
            "specificity",
            "balanced_accuracy",
            "f1_pneumonia",
            "macro_f1",
            "precision_pneumonia",
        ]:
            sums.setdefault(key, []).append(float(mt[key]))
        sums.setdefault("train_s", []).append(
            json.loads((r / f"{name}_100_{sd}.json").read_text())["train_s"]
        )
        rr = mt["roc_pr"]
        rec = np.r_[0, rr["recall"][1:]]
        pr = rr["precision"]
        sums.setdefault("pr_trapz", []).append(float(np.trapezoid(pr, rec)))
    d["models"][name] = dict(
        mean={key: [float(np.mean(a)), float(np.std(a, ddof=1))] for key, a in sums.items()},
        test=e["test"],
        grid=e.get("grid"),
        tau=e["thresholds"],
        val=e["validation"],
    )
    print(name, d["models"][name]["mean"])
(dst / "charts.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), "utf8")
