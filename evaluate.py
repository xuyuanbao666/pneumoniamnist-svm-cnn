"""Score locked classifiers. External labels never enter fit_upgrade.py or the review thresholds."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import models as m
from fit_upgrade import BASE, R, dev, extract, norm, partition, save, sigmoid, small
from predict import Pair

torch.set_num_threads(4)


def descriptor(x):
    z = x.astype(np.float32).reshape(-1, 16, 8, 16, 8).mean((2, 4)).reshape(-1, 256) / 255.0
    return (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 0.01)


def dist(x, bank):
    ret = []
    for a in np.array_split(descriptor(x), 1 + len(x) // 128):
        d = torch.cdist(torch.tensor(a), torch.tensor(bank)) / 16
        ret.extend(d.topk(5, largest=False).values.mean(1).numpy().tolist())
    return np.array(ret)


def features(x):
    return np.concatenate(
        [m.extract_medical_features(norm(small(a))) for a in np.array_split(x, 1 + len(x) // 240)]
    )


class Improved:
    def __init__(self, seed=42, device="cpu"):
        name = str(seed) + "_"
        self.info = json.loads((R / (name + "fit.json")).read_text())
        self.device = device
        self.thresholds = [self.info[n]["tau"] for n in ["SVM", "CNN"]]
        self.c = m.ResSECNN()
        self.c.load_state_dict(
            torch.load(R / (name + "CNN.pt"), map_location="cpu", weights_only=True)
        )
        self.c.to(device).eval()
        s = torch.load(R / (name + "SVM.pt"), map_location="cpu", weights_only=True)
        self.s = m.WeightedRFFSVM(2100)
        self.s.load_state_dict(s["state"])
        self.s.to(device).eval()
        self.mu = s["mu"].numpy()
        self.sd = s["sd"].numpy()

    def score(self, images, ft=None):
        if ft is None:
            ft = features(images)
        t0 = time.perf_counter()
        with torch.no_grad():
            raw = (
                torch.cat(
                    [
                        self.s(torch.tensor(v, device=self.device))
                        for v in np.array_split((ft - self.mu) / self.sd, 1 + len(ft) // 256)
                    ]
                )
                .cpu()
                .numpy()
            )
        t1 = time.perf_counter()
        z1 = (raw[:, 1] - raw[:, 0]).astype("float64")
        z2 = extract(self.c, norm(images), self.device)[0]
        self.time = [1000 * (t1 - t0), 1000 * (time.perf_counter() - t1)]
        logits = np.stack([z1, z2])
        b = np.array([self.info[n]["beta"] for n in ["SVM", "CNN"]])
        return sigmoid(logits), sigmoid(b[:, 0, None] * logits + b[:, 1, None])


def metric(y, p, t):
    y = y.astype(int)
    pos = p >= t
    fp = int(sum(pos & (y == 0)))
    fn = int(sum(~pos & (y == 1)))
    neg = int(sum(y == 0))
    num = int(y.sum())
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p - y)[bins == k].sum()) for k in range(10)) / len(p)
    return dict(
        n=len(y),
        negative=neg,
        positive=num,
        fp=fp,
        fn=fn,
        spec=1 - fp / neg,
        sens=1 - fn / num if num else None,
        acc=1 - (fp + fn) / len(y),
        brier=float(np.mean((p - y) ** 2)),
        ece=float(ece),
        auc=m.compute_roc_pr(y, p)["auc_roc"] if num else None,
    )


def main(h, which):
    bankfile = R / "review.npz"
    db = np.load(R / "images128.npz")
    sp = np.load(BASE / "results/split.npz")
    idx = sp["test"]
    y = sp["test_y"][idx]
    if not bankfile.exists():
        bank = descriptor(db["train"][sp["train"]])
        hold = dist(db["val"][sp["val"]][partition()[2]], bank)
        limit = float(np.quantile(hold, 0.95, method="higher"))
        np.savez_compressed(bankfile, bank=bank, limit=limit)
    d = np.load(bankfile)
    bank = d["bank"]
    limit = float(d["limit"])
    print("review limit", limit, flush=True)
    ext = np.load(h / "external.npz")
    datas = {"internal": (db["test"][idx], y, idx), "NIH": (ext["x"], ext["y"], ext["idx"])}
    if which == "base":
        orig = Pair(device=dev)
        seqs = ["SVM", "Full"]
    for k, (x, y, ix) in datas.items():
        print(k, len(y), flush=True)
        cache = h / (k + "_feature.npy")
        if not cache.exists():
            np.save(cache, features(x))
        ft = np.load(cache)
        df = h / (k + "_d.npy")
        if not df.exists():
            np.save(df, dist(x, bank))
        distance = np.load(df)
        ood = distance > limit
        if which == "base":
            if k == "internal":
                probs = np.stack(
                    [np.load(BASE / f"results/{n}_100_42.npz")["test"][ix] for n in seqs]
                )
            else:
                x0 = small(x).astype("float32") / 255
                probs = np.stack(
                    [
                        np.concatenate([fn(b) for b in np.array_split(x0, 1 + len(x0) // 128)])
                        for fn in [orig.svm, orig.cnn]
                    ]
                )
            raw = probs
            ts = [0.5, 0.5]
        else:
            net = Improved(int(which), dev)
            raw, probs = net.score(x, ft)
            ts = net.thresholds
        report = dict(
            review_cut=limit,
            review_n=int(ood.sum()),
            review_neg=int(sum(ood & (y == 0))),
            review_pos=int(sum(ood & (y == 1))),
        )
        for j, name in enumerate(["SVM", "CNN"]):
            t = ts[j]
            p = probs[j]
            r = metric(y, p, t)
            q = metric(y, raw[j], 0.5)
            review = ood | (np.abs(p - t) <= 0.05)
            r.update(
                tau=t,
                brier_before=q["brier"],
                ece_before=q["ece"],
                review=int(sum(review)),
                reviewFP=int(sum(review & (y == 0) & (p >= t))),
                reviewFN=int(sum(review & (y == 1) & (p < t))),
            )
            report[name] = r
            print(name, r, flush=True)
        save(which + "_" + k + ".json", report)
        np.savez_compressed(
            R / (which + "_" + k + ".npz"),
            ids=ix,
            labels=y,
            raw=raw,
            prob=probs,
            ts=np.array(ts),
            distance=distance,
        )


if __name__ == "__main__":
    for which in sys.argv[2:]:
        main(Path(sys.argv[1]), which)
