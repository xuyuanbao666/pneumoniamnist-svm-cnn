"""Local CPU/GPU inference, no image files written."""

import time
from pathlib import Path

import torch

import models as m

ROOT = Path(__file__).resolve().parent


class Pair:
    def __init__(self, out=ROOT / "results", device="cpu"):
        self.device = torch.device(device)

        def read(name):
            return torch.load(out / (name + ".pt"), map_location="cpu", weights_only=True)

        a, b = read("SVM"), read("Full")
        self.mu, self.sd = a["mu"].numpy(), a["sd"].numpy()
        self.a, self.b = a["a"], a["b"]
        self.s = m.WeightedRFFSVM(2100)
        self.s.load_state_dict(a["state"])
        m.RESIDUAL = m.USE_SE = True
        self.c = m.ResSECNN()
        self.c.load_state_dict(b["state"])
        self.c.to(device).eval()
        self.s.to(device).eval()

    def svm(self, x):
        f = (m.extract_medical_features(x) - self.mu) / self.sd
        return m.eval_rbf_svm(self.s, self.a, self.b, f, self.device)[0]

    def cnn(self, x):
        return m.eval_resse_cnn(self.c, x, self.device, batch_size=len(x))[0]

    def explain(self, x):
        start = time.perf_counter()
        a = float(self.svm(x[None])[0])
        mid = time.perf_counter()
        b = float(self.cnn(x[None])[0])
        end = time.perf_counter()
        cam, _ = m.compute_gradcam(self.c, x, self.device)
        return [a, b], [(mid - start) * 1000, (end - mid) * 1000], cam
