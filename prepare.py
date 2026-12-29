"""Convert downloaded parquet sources. Pass the download directory as argv[1]."""

import hashlib
import io
import json
from pathlib import Path

import duckdb
import numpy as np
from PIL import Image, ImageOps

base = Path(__file__).resolve().parent


r = base / "upgrade"
r.mkdir(exist_ok=True)


def load(h, stem):
    p = h / (stem + ".parquet")
    v = duckdb.read_parquet(str(p))
    print(stem, v.columns, v.types, len(v), flush=True)
    return v


def image(obj, size):
    im = Image.open(io.BytesIO(obj["bytes"])).convert("L")
    assert im.size == (224, 224)
    return np.array(im.resize((size, size), Image.Resampling.LANCZOS))


def convert_pediatric(h):
    data = {}
    info = {}
    f = base / "data/pneumoniamnist_64.npz"
    orig = np.load(f, allow_pickle=False) if f.is_file() else None
    expected = {
        "train": "c294c2ea05ef591a6b73b9bd00f91a484c9a25e52d05a0d199e17acf1786c0c4",
        "val": "3c2343d040600a6fae294752a22429c4d4bca587f26f2ce39e57521e70fa1353",
        "test": "634853e9bcc8785352d3556d30f6f460f74edcc3d13a0e4bb116e9c1dfe660bb",
    }

    for k in ["train", "validation", "test"]:
        rows = load(h, "pneumonia" + k).fetchall()
        key = "val" if k == "validation" else k
        y = np.array([x[1][0] for x in rows])
        if orig is not None and not np.array_equal(y, orig[key + "_labels"].ravel()):
            raise ValueError("Label mismatch: " + key)
        x = np.stack([image(row[-1], 128) for row in rows])
        if key == "test" and not np.array_equal(y, np.load(base / "results/split.npz")["test_y"]):
            raise ValueError("Unexpected test labels.")
        if hashlib.sha256(x.tobytes()).hexdigest() != expected[key]:
            raise ValueError(
                "Pixel mismatch for " + key + ". Use Pillow 11.3.0 and verify the Parquet hashes."
            )
        data[key] = x
        if orig is None:
            continue
        ref = orig[key + "_images"]
        corr = np.array(
            [
                np.corrcoef(np.array(Image.fromarray(j).resize((64, 64))).flatten(), i.flatten())[
                    0, 1
                ]
                for j, i in zip(x, ref)
            ]
        )
        assert corr.min() > 0.95
        data[key] = x
        info[key] = [len(x), float(corr.min()), float(corr.mean())]
        print(key, info[key], flush=True)
    np.savez_compressed(r / "images128.npz", **data)
    if info:
        print("Alignment:", info)


def normals(h):
    files = [h / "shenzhen" / ("CHNCXR_%04d_0.png" % i) for i in range(1, 21)]
    imgs = []
    records = []
    for f in files:
        x = Image.open(f).convert("L")
        imgs.append(np.array(ImageOps.fit(x, (128, 128), method=Image.Resampling.LANCZOS)))
        records.append([f.name, hashlib.sha256(f.read_bytes()).hexdigest()])
    np.save(r / "normal.npy", np.array(imgs))
    (r / "normal_files.json").write_text(json.dumps(records, indent=1))
    print("normal", len(files), np.mean(imgs))


def external(h):
    seen = {
        hashlib.sha256(i.tobytes()).digest()
        for x in np.load(r / "images128.npz").values()
        for i in x
    }
    seen.update(hashlib.sha256(i.tobytes()).digest() for i in np.load(r / "normal.npy"))
    files = []
    xs = []
    ys = []
    n = 0
    removed = 0
    source = duckdb.connect().execute(
        "select * from read_parquet(?)", [str(h / "chesttest.parquet")]
    )
    while True:
        rr = source.fetchmany(256)
        if not rr:
            break
        for path, y, pic in rr:
            n += 1
            assert len(y) == 14
            if not (y[6] or sum(y) == 0):
                continue
            x = image(pic, 128)
            sha = hashlib.sha256(x.tobytes()).digest()
            if sha in seen:
                removed += 1
                continue
            seen.add(sha)
            xs.append(x)
            ys.append(y[6])
            files.append(int(Path(path).stem))
    print(n, removed, np.bincount(ys), flush=True)
    assert n == 22433 and len(set(files)) == len(files)
    np.savez_compressed(h / "external.npz", x=np.array(xs), y=np.array(ys), idx=np.array(files))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("steps", nargs="+", choices=["internal", "normal", "external"])
    a = p.parse_args()
    for step in a.steps:
        {"internal": convert_pediatric, "normal": normals, "external": external}[step](a.directory)
