import argparse
import json
import os
import platform
import statistics
import time

import numpy as np
import torch

from predict import ROOT, Pair, m
from train import save


def run(out):
    torch.set_num_threads(4)
    x = np.load(m.DATA_PATH)["test_images"].astype("float32") / 255
    ids = np.load(out / "split.npz")["test"]
    result = dict(
        cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        torch=str(torch.__version__),
        bytes={n: (out / (n + ".pt")).stat().st_size for n in ["SVM", "Full"]},
        measurements=[],
    )
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        pair = Pair(out, dev)
        for name, fn in [("SVM", pair.svm), ("Full", pair.cnn)]:
            p = np.concatenate([fn(x[i : i + 32]) for i in range(0, len(x), 32)])
            ref = np.load(out / (name + "_100_42.npz"))["test"]
            for t in json.loads((out / (name + "_100_42.json")).read_text())["thresholds"].values():
                assert np.array_equal(p >= t, ref >= t), (dev, name, t)
            for n in (1, 32, 256):

                def forward(i):
                    batch = x[ids[(np.arange(n) + i * n) % len(ids)]]
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    fn(batch)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    return 1000 * (time.perf_counter() - start)

                for j in range(5):
                    forward(j)
                times = [forward(j) for j in range(30)]
                med = statistics.median(times)
                result["measurements"].append(
                    dict(
                        device=dev,
                        model=name,
                        n=n,
                        ms=med,
                        ms_each=med / n,
                        fps=1000 * n / med,
                        p95=float(np.percentile(times, 95)),
                        raw_ms=times,
                    )
                )
                print(dev, name, n, med, 1000 * n / med, flush=True)
    save(out / "benchmark.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=type(ROOT), default=ROOT / "rerun")
    run(p.parse_args().out)
