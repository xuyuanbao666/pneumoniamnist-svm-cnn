"""Reproduce the slide 18 feature panels on CPU using the deployed seed-42 checkpoints."""

import hashlib
import json

import matplotlib
import numpy as np
import torch
from PIL import Image

import models as m
from predict import ROOT, Pair

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

torch.set_num_threads(4)
out = ROOT / "figures"
out.mkdir(exist_ok=True)
v = np.load(m.DATA_PATH)
imgs = v["test_images"]
y = v["test_labels"].ravel()
p = Pair()


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


audit = dict(
    torch=str(torch.__version__),
    device="cpu",
    source={k: sha(ROOT / "results" / (k + ".pt")) for k in ("SVM", "Full")},
    predictions={},
    layers={},
)
for i in [3, 0, 1, 28, 83, 88, 571]:
    a = imgs[i].astype(np.float32) / 255
    scores, _, cam = p.explain(a)
    for j, name in enumerate(("SVM", "Full")):
        saved = np.load(ROOT / "results" / (name + "_100_42.npz"))["test"][i]
        assert abs(scores[j] - saved) < 0.0006
        for t in [0.44, 0.50, 0.79]:
            assert (scores[j] >= t) == (saved >= t)
    audit["predictions"][i] = dict(label=int(y[i]), svm=scores[0], cnn=scores[1])
    print(i, y[i], scores)
    Image.fromarray(imgs[i]).save(out / f"input_{i}.png")
    # Same response palette as the browser, sampled at 68% opacity.
    k = np.rint(cam * 255) / 255
    c = np.array([[45, 81, 155], [33, 204, 203], [255, 233, 104], [238, 66, 42]])
    colors = np.stack([np.interp(k, [0, 1 / 3, 2 / 3, 1], ch) for ch in c.T], -1)
    alpha = (0.68 * (0.08 + 0.92 * np.sqrt(k)))[:, :, None]
    Image.fromarray(
        np.rint((1 - alpha) * imgs[i, :, :, None] + alpha * colors).astype("uint8")
    ).save(out / f"cam_{i}.png")
x = imgs[28].astype("float32") / 255
f = m.extract_medical_features(x[None])[0]
assert len(f) == 2100
store = {"handcrafted": f, "input": x}


# Collect actual values entering the deployed SVM and actual CNN stage outputs.
def record_input(module, args):
    store["svm_input"] = args[0].detach().cpu().numpy()[0]


hook = p.s.register_forward_pre_hook(record_input)
score = p.svm(x[None])
hook.remove()
np.testing.assert_allclose(store["svm_input"], ((f - p.mu) / p.sd)[0], atol=1e-6)


def watch(name):
    def hook(module, inp, t):
        store[name] = t.detach().cpu().numpy()[0].copy()

    return hook


hooks = [getattr(p.c, n).register_forward_hook(watch(n)) for n in ("layer1", "layer2", "layer3")]
pred = p.cnn(x[None])
[h.remove() for h in hooks]
assert abs(pred[0] - audit["predictions"][28]["cnn"]) < 1e-5
# Average overlapping HOG blocks for the same cell. Use the 9 gradient orientations.
hist = np.zeros((8, 8, 9))
ct = np.zeros((8, 8, 1))
for i, row in enumerate(f[:1764].reshape(7, 7, 2, 2, 9)):
    for j, h in enumerate(row):
        hist[i : i + 2, j : j + 2] += h
        ct[i : i + 2, j : j + 2] += 1
hist /= ct
store["hog_cells"] = hist
fig = plt.figure(figsize=(3.2, 3.2), facecolor="#0c2238")
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")
ax.set_xlim(0, 8)
ax.set_ylim(8, 0)
for i, j, k in np.ndindex(hist.shape):
    t = k * np.pi / 9
    amp = hist[i, j, k] / hist.max()
    if amp < 0.08:
        continue
    dx, dy = 0.46 * amp * np.cos(t), 0.46 * amp * np.sin(t)
    ax.plot(
        [j + 0.5 - dx, j + 0.5 + dx],
        [i + 0.5 - dy, i + 0.5 + dy],
        lw=1.6,
        color="#e2f2fc",
        alpha=0.28 + 0.72 * amp,
        solid_capstyle="round",
    )
fig.savefig(out / "hog.png", dpi=160)
plt.close()
# Verify the local code map against all 256 LBP histogram entries.
pad = np.pad(x, 1, mode="edge")
q = np.zeros_like(x, dtype=np.uint8)
for bit, (dy, dx) in enumerate(
    [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
):
    q |= (pad[1 + dy : 65 + dy, 1 + dx : 65 + dx] >= x).astype(np.uint8) << bit
q = q >> 4
lbp = np.stack(
    [
        np.bincount(a.ravel(), minlength=16) / 256
        for a in q.reshape(4, 16, 4, 16).transpose(0, 2, 1, 3).reshape(16, 16, 16)
    ]
)
np.testing.assert_allclose(lbp.ravel(), f[1764:2020])
store["lbp_codes"] = q
cmap = LinearSegmentedColormap.from_list("Ink", ["#0b2037", "#365e85", "#91c3d8", "#f3fbff"])


def save(arr, file, pal):
    plt.imsave(out / file, arr, cmap=pal)


save(q, "lbp.png", cmap)
save(f[2020:2036].reshape(4, 4).repeat(64, 0).repeat(64, 1), "gray.png", cmap)
pal = LinearSegmentedColormap.from_list(
    "Layer", ["#112338", "#216a84", "#70bcba", "#f1d797", "#fff9dc"]
)
for n in ["layer1", "layer2", "layer3"]:
    feat = store[n]
    rms = np.sqrt(np.mean(feat**2, axis=0))
    audit["layers"][n] = dict(
        shape=list(feat.shape), rms_min=float(rms.min()), rms_max=float(rms.max())
    )
    store[n + "_rms"] = rms
    save(rms, n + ".png", pal)
np.savez_compressed(out / "case28_features.npz", **store)
audit["method"] = (
    "Sample #28. HOG mean of overlapping blocks, 4-bit LBP code map verified against all histograms, 4x4 regional means. Per-pixel RMS across channels, independently normalized within each CNN stage."
)
(out / "run.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), "utf8")
print(audit["layers"])
