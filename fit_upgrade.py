"""Fresh high-resolution protocol. No access to test outcomes in fitting or selection."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

import models as m

BASE = Path(__file__).resolve().parent
R = BASE / "upgrade"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save(file, x):
    (R / file).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), "utf8")


def norm(x):
    x = x.astype("float32")
    lo = x.min(axis=(-1, -2), keepdims=True)
    hi = x.max(axis=(-1, -2), keepdims=True)
    return (x - lo) / np.maximum(hi - lo, 1.0)


def small(x):
    return np.array(
        [np.array(Image.fromarray(i).resize((64, 64), Image.Resampling.LANCZOS)) for i in x]
    )


def partition():
    y = np.load(BASE / "results/split.npz")["val_y"]
    rng = np.random.default_rng(4261)
    parts = [np.split(rng.permutation(np.flatnonzero(y == k)), 3) for k in [0, 1]]
    return [np.sort(np.r_[a, b]) for a, b in zip(*parts)]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -45, 45)))


def platt(logits, y):
    # convex penalized fit of positive slope plus intercept by Newton iteration
    X = np.c_[np.asarray(logits, dtype=float), np.ones(len(y))]
    beta = np.array([1.0, 0.0])
    for i in range(80):
        p = sigmoid(X @ beta)
        d = np.linalg.solve(
            (X.T * (p * (1 - p))) @ X + np.diag([1.0, 1e-6]), X.T @ (p - y) + [beta[0], 0]
        )

        def loss(b):
            z = X @ b
            return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * b[0] ** 2

        while loss(beta - d) > loss(beta) + 1e-12:
            d *= 0.5
        beta -= d
        if np.max(abs(d)) < 1e-8:
            break
    assert (
        beta[0] > 0
        and np.all(np.isfinite(beta))
        and np.max(np.abs(X.T @ (sigmoid(X @ beta) - y) + [beta[0], 0])) < 1e-5
    )
    return beta.tolist()


def align(img):
    return np.array(
        ImageOps.fit(
            ImageOps.exif_transpose(img).convert("L"), (128, 128), method=Image.Resampling.LANCZOS
        )
    )


def calib(scores, y, method):
    sel, cal, thr = partition()
    beta = platt(scores[cal], y[cal])
    prob = sigmoid(scores * beta[0] + beta[1])
    # use a fine grid to avoid rounding errors on the CPU GUI
    grid = np.arange(1, 1000) / 1000
    target = [
        (float(np.mean(prob[thr][y[thr] == 0] < t)), float(t))
        for t in grid
        if np.mean(prob[thr][y[thr] == 1] >= t) >= 0.95
    ]
    peak = max(t[0] for t in target)
    ts = [t for spec, t in target if spec == peak]
    tau = max(ts)
    return dict(
        beta=beta,
        tau=tau,
        threshold_sensitivity=float(np.mean(prob[thr][y[thr] == 1] >= tau)),
        threshold_specificity=peak,
    )


def extract(net, x, device):
    net.eval()
    with torch.no_grad():
        pooled = []

        def tap(mod, args, o):
            pooled.append(o.detach().cpu().numpy().copy())

        handle = net.drop.register_forward_hook(tap)
        try:
            pred = torch.cat(
                [
                    net(torch.from_numpy(batch[:, None]).to(device))
                    for batch in np.array_split(x, (len(x) + 63) // 64)
                ]
            )
        finally:
            handle.remove()
    return (pred[:, 1] - pred[:, 0]).cpu().numpy().astype("float64"), np.concatenate(pooled)


def fit(seed=42):
    torch.set_num_threads(4)
    m.SEED = seed
    m.USE_SE = m.RESIDUAL = m.AUG = True
    data = np.load(R / "images128.npz")
    split = np.load(BASE / "results/split.npz")
    raw = np.load(m.DATA_PATH)
    aux = np.load(R / "normal.npy")
    xa = data["train"][split["train"]]
    vy = split["val_y"]
    v = data["val"][split["val"]]
    assert len(aux) >= 16
    xs = np.concatenate((xa, aux))
    ys = np.r_[raw["train_labels"].ravel()[split["train"]], np.zeros(len(aux), dtype=int)]
    assert len(set(hashlib.sha256(t.tobytes()).digest() for t in xs)) == len(xs)
    assert not {hashlib.sha256(t.tobytes()).digest() for t in xs}.intersection(
        hashlib.sha256(t.tobytes()).digest() for t in v
    )
    sel, cal, thr = partition()
    np.savez(R / "partitions.npz", select=sel, calibrate=cal, threshold=thr)
    info = dict(
        seed=seed,
        aux=len(aux),
        device=str(dev),
        torch=str(torch.__version__),
        classes=np.bincount(ys).tolist(),
        split=[np.bincount(vy[g]).tolist() for g in (sel, cal, thr)],
    )
    print(info, flush=True)
    prefix = str(seed) + "_"
    start = time.time()
    ft = m.extract_medical_features(norm(small(xs)))
    fv = m.extract_medical_features(norm(small(v)))
    mu = ft.mean(0, keepdims=True)
    sd = ft.std(0, keepdims=True) + 1e-6
    ft = (ft - mu) / sd
    fv = (fv - mu) / sd
    cw = (len(ys) / (2 * np.bincount(ys))).tolist()
    best = -1
    grid = {}
    for g in [0.00025, 0.0005, 0.001, 0.002]:
        cur = m.train_rbf_svm(
            ft,
            ys,
            fv[sel],
            vy[sel],
            cw,
            gamma=g,
            epochs=25,
            batch_size=256,
            lr=0.003,
            wd=0.001,
            device=dev,
        )
        grid[str(g)] = [cur[-2], cur[-1]]
        if cur[-2] > best:
            svm = cur[0]
            best = cur[-2]
            gamma = g
    with torch.no_grad():
        s = svm(torch.tensor(fv, device=dev)).cpu().numpy()
    margin = (s[:, 1] - s[:, 0]).astype(float)
    info["SVM"] = dict(
        grid=grid, gamma=gamma, **calib(margin, vy, "svm"), seconds=time.time() - start
    )
    torch.save(
        dict(state=svm.cpu().state_dict(), mu=torch.tensor(mu), sd=torch.tensor(sd)),
        R / (prefix + "SVM.pt"),
    )
    print(info["SVM"], flush=True)
    # Duplicate each normal once per epoch with independent online augmentation. No additional class weighting for CNN.
    idx = np.r_[np.arange(len(ys)), np.where(ys == 0)[0]]
    start = time.time()
    m.set_seed(seed)
    net, history, _, auc, ep = m.train_resse_cnn(
        norm(xs)[idx],
        ys[idx],
        norm(v)[sel],
        vy[sel],
        [1.0, 1.0],
        epochs=25,
        batch_size=64,
        lr=0.001,
        device=dev,
    )
    z, vec = extract(net, norm(v), dev)
    info["CNN"] = dict(
        history=history, best_auc=auc, epoch=ep, seconds=time.time() - start, **calib(z, vy, "cnn")
    )
    torch.save(net.cpu().state_dict(), R / (prefix + "CNN.pt"))
    save(prefix + "fit.json", info)
    print(info["CNN"]["tau"], ep, info["CNN"]["seconds"], flush=True)


if __name__ == "__main__":
    for seed in map(int, sys.argv[1:] or [42]):
        fit(seed)
