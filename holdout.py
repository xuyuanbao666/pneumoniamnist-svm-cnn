import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from evaluate import Improved, dist
from fit_upgrade import BASE, R, align, partition, platt, save
from predict import Pair


def run(h):
    ims = []
    first = []
    for i in range(21, 65):
        with Image.open(h / "shenzhen" / ("CHNCXR_%04d_0.png" % i)) as f:
            ims.append(align(f))
            first.append(
                np.asarray(ImageOps.fit(f.convert("L"), (64, 64), method=Image.Resampling.BICUBIC))
            )
    x = np.array(ims)
    x0 = np.array(first).astype("float32") / 255.0
    tr = np.load(R / "normal.npy")
    assert len({a.tobytes() for a in np.concatenate([tr, x])}) == 64
    net = Improved()
    orig = Pair()
    raw, prob = net.score(x)
    old = [orig.svm(x0), orig.cnn(x0)]
    bank = np.load(R / "review.npz")
    distance = dist(x, bank["bank"])
    rep = dict(n=len(x), review=int(sum(distance > bank["limit"])))
    for j, k in enumerate(["SVM", "CNN"]):
        rep[k] = dict(fp_base=int(sum(old[j] >= 0.5)), fp=int(sum(prob[j] >= net.thresholds[j])))
    print(rep)
    save("SZ_negative.json", rep)
    np.savez_compressed(
        R / "SZ_negative.npz", ids=np.arange(21, 65), scores=prob, original=old, distance=distance
    )
    # Validate the deployed model's fitted coefficients with the robust optimizer, using the same validation slice.
    a = np.load(R / "images128.npz")
    sp = np.load(BASE / "results/split.npz")
    sel, cal, thr = partition()
    original, calibrated = net.score(a["val"][sp["val"]])
    for j, key in enumerate(["SVM", "CNN"]):
        z = np.log(original[j] / (1 - original[j]))
        b = platt(z[cal], sp["val_y"][cal])
        print(key, b, net.info[key]["beta"])
        assert np.allclose(b, net.info[key]["beta"], atol=0.002)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
