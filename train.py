"""Run all experiments. Resume only within the same output directory."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

import models as m

SEEDS = [42, 123, 2026]
RATIOS = [100, 5, 10, 25, 50, 75]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def stamp():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def metrics(y, p, t=0.5):
    return {
        k: v for k, v in m.compute_binary_metrics(y, p, t).items() if k not in ["roc_pr", "y_pred"]
    }


def data(out):
    x, y, v, w, t, u = m.load_pneumoniamnist()
    seen = {}
    ids = []
    dup = []
    for name, arr, lab in [("train", x, y), ("val", v, w), ("test", t, u)]:
        ix = []
        for i, (im, label) in enumerate(zip(arr, lab)):
            h = hashlib.sha256(im.tobytes()).hexdigest()
            if h in seen:
                assert seen[h][2] == label
                dup.append([name, i, *seen[h]])
            else:
                seen[h] = [name, i, int(label)]
                ix.append(i)
        ids.append(np.array(ix))
    a, b, c = ids
    info = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "cpu",
        bf16=DEVICE.type == "cuda" and torch.cuda.is_bf16_supported(),
        md5=hashlib.md5(Path(m.DATA_PATH).read_bytes()).hexdigest(),
        train=np.bincount(y[a]).tolist(),
        val=np.bincount(w[b]).tolist(),
        test=np.bincount(u[c]).tolist(),
        duplicates=dup,
    )
    assert info["md5"] == "8f4eceb4ccffa70c672198ea285246c6"
    save(out / "protocol.json", info)
    np.savez(out / "split.npz", train=a, val=b, test=c, val_y=w[b], test_y=u)
    return x[a], y[a], v[b], w[b], t, u, a, c


def subset(y, seed, ratio):
    rng = np.random.default_rng(seed)
    parts = [rng.permutation(np.flatnonzero(y == k)) for k in (0, 1)]
    n = round(len(y) * ratio / 100)
    n0 = round(len(parts[0]) * ratio / 100)
    return np.sort(np.r_[parts[0][:n0], parts[1][: n - n0]])


def run(out):
    torch.set_num_threads(4)
    x, y, v, w, t, u, a, c = data(out)
    for ratio in RATIOS:
        for seed in SEEDS:
            ix = subset(y, seed, ratio)
            lab = y[ix]
            weight = (len(ix) / (2 * np.bincount(lab))).tolist()
            names = ["SVM", "Full"]
            for name in names:
                key = f"{name}_{ratio}_{seed}"
                file = out / (key + ".json")
                if file.exists():
                    continue
                print(time.strftime("%H:%M:%S"), key, len(ix), flush=True)
                m.SEED = seed
                m.RESIDUAL = m.USE_SE = m.AUG = True
                meta = dict(name=name, seed=seed, ratio=ratio, n=len(ix), weights=weight)
                start = stamp()
                if name == "SVM":
                    f = m.extract_medical_features(x[ix])
                    fv = m.extract_medical_features(v)
                    mu = f.mean(0, keepdims=True)
                    sd = f.std(0, keepdims=True) + 1e-6
                    f = (f - mu) / sd
                    fv = (fv - mu) / sd
                    meta["features_s"] = stamp() - start
                    grid = {}
                    best = -1
                    for g in (0.00025, 0.0005, 0.001, 0.002):
                        b0 = stamp()
                        result = m.train_rbf_svm(
                            f,
                            lab,
                            fv,
                            w,
                            weight,
                            gamma=g,
                            epochs=25,
                            batch_size=256,
                            lr=0.003,
                            wd=0.001,
                            device=DEVICE,
                        )
                        grid[str(g)] = dict(auc=result[-2], seconds=stamp() - b0, epoch=result[-1])
                        if result[-2] > best:
                            net, aa, bb, history, fit, best, epoch = result
                            gamma = g
                    meta.update(grid=grid, gamma=gamma, platt=[aa, bb])
                    pre = dict(mu=torch.tensor(mu), sd=torch.tensor(sd), a=aa, b=bb)
                    pv = m.eval_rbf_svm(net, aa, bb, fv, DEVICE)[0]
                else:
                    net, history, fit, best, epoch = m.train_resse_cnn(
                        x[ix], lab, v, w, weight, device=DEVICE
                    )
                    pv = m.eval_resse_cnn(net, v, DEVICE)[0]
                    pre = {}
                choices = m.threshold_sweep(w, pv)
                thresholds = dict(
                    default=0.5,
                    youden=round(choices["youden_tau"], 2),
                    high=round(choices["high_sens_tau"], 2),
                )
                meta.update(
                    train_s=stamp() - start,
                    fit_s=fit,
                    history=history,
                    epoch=epoch,
                    val_auc=best,
                    params=sum(p.numel() for p in net.parameters()),
                    thresholds=thresholds,
                )
                if ratio == 100 and seed == 42 and name in ["Full", "SVM"]:
                    torch.save(
                        dict(state={k: p.cpu() for k, p in net.state_dict().items()}, **pre),
                        out / (name + ".pt"),
                    )
                # Test is used only after training, calibration and threshold selection.
                if name == "SVM":
                    pt = m.eval_rbf_svm(
                        net, aa, bb, (m.extract_medical_features(t) - mu) / sd, DEVICE
                    )[0]
                else:
                    pt = m.eval_resse_cnn(net, t, DEVICE)[0]
                meta["validation"] = {k: metrics(w, pv, th) for k, th in thresholds.items()}
                meta["test"] = {k: metrics(u[c], pt[c], th) for k, th in thresholds.items()}
                meta["official"] = metrics(u, pt)
                np.savez_compressed(out / (key + ".npz"), train_ids=a[ix], val=pv, test=pt)
                save(file, meta)
                print(
                    "DONE",
                    key,
                    round(meta["train_s"], 2),
                    meta["test"]["default"]["confusion_matrix"],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "rerun")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    run(out)
