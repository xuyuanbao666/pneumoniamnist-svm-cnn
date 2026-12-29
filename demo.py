"""Loopback-only browser UI. Replay uses saved scores; live inference requires local assets."""

import argparse
import base64
import io
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
R = ROOT / "upgrade"
ORIGIN_DATA = ROOT / "data" / "pneumoniamnist_64.npz"
ASSETS = [
    ROOT / name
    for name in (
        "upgrade/images128.npz",
        "upgrade/review.npz",
        "results/SVM.pt",
        "results/Full.pt",
        "upgrade/42_CNN.pt",
        "upgrade/42_SVM.pt",
    )
]


def read(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


class Scores:
    """Frozen seed-42 test rows. No images or model dependencies are needed."""

    def __init__(self):
        with np.load(RESULTS / "split.npz") as split:
            ids = split["test"].tolist()
            self.y = split["test_y"]
        self.index = {v: k for k, v in enumerate(ids)}
        for split, idx, _, match, _ in read(RESULTS, "protocol.json")["duplicates"]:
            if split == "test":
                self.index[idx] = self.index[match]
        with np.load(R / "42_internal.npz") as saved:
            if saved["ids"].tolist() != ids or not np.array_equal(saved["labels"], self.y[ids]):
                raise ValueError("Mismatched test split")
            self.prob = saved["prob"]
            self.raw = saved["raw"]
            self.distances = saved["distance"]
            tuned = saved["ts"].tolist()
        with np.load(R / "base_internal.npz") as baseline:
            if baseline["ids"].tolist() != ids:
                raise ValueError("Mismatched baseline")
            self.scores = baseline["prob"]
        self.limit = read(R, "42_internal.json")["review_cut"]
        self.info = dict(
            ids=ids,
            y=self.y[ids].tolist(),
            scores=self.scores.tolist(),
            thresholds=[read(RESULTS, n + "_100_42.json")["thresholds"] for n in ("SVM", "Full")],
            cal=self.prob.tolist(),
            tuned=tuned,
            limit=self.limit,
            external=read(R, "42_NIH.json"),
            live=False,
            baseline_live=False,
        )

    def case(self, i):
        row = self.index[i]
        return dict(
            id=i,
            label=int(self.y[i]),
            distance=float(self.distances[row]),
            low=False,
            scores=self.scores[:, row].tolist(),
            new=dict(raw=self.raw[:, row].tolist(), scores=self.prob[:, row].tolist()),
        )


def encoded(im):
    from PIL import Image

    buff = io.BytesIO()
    Image.fromarray(im).save(buff, "PNG")
    return "data:image/png;base64," + base64.b64encode(buff.getvalue()).decode("ascii")


def encode_heat(cam):
    return base64.b64encode((cam * 255).round().astype("uint8").tobytes()).decode("ascii")


class Live(Scores):
    def __init__(self):
        super().__init__()
        import torch

        from evaluate import Improved
        from predict import Pair

        torch.set_num_threads(4)
        self.lock = threading.Lock()
        self.pair = Pair(RESULTS)
        self.v2 = Improved()
        with np.load(R / "images128.npz") as d:
            self.hires = d["test"]
        with np.load(R / "review.npz") as ref:
            self.bank = ref["bank"]
        self.x = None
        if ORIGIN_DATA.is_file():
            from fetch_study_data import sha
            from setup_demo import DATA_HASH

            if sha(ORIGIN_DATA) != DATA_HASH:
                raise ValueError("Unexpected 64px benchmark file")
            with np.load(ORIGIN_DATA) as db:
                self.x = db["test_images"]
        self.info.update(live=True, baseline_live=self.x is not None, tuned=self.v2.thresholds)

    def case(self, i):
        return self.predict(self.hires[i], None if self.x is None else self.x[i], i, None)

    def upload(self, body):
        from PIL import Image, ImageOps

        from fit_upgrade import align

        try:
            with Image.open(io.BytesIO(body), formats=["PNG", "JPEG"]) as image:
                if image.width * image.height > 20_000_000:
                    raise ValueError()
                source = ImageOps.exif_transpose(image).convert("L")
                im = np.array(ImageOps.fit(source, (64, 64), method=Image.Resampling.BICUBIC))
                hires = align(source)
        except (OSError, Image.DecompressionBombError, ValueError, SyntaxError):
            raise ValueError("请使用 12 MB、2000 万像素以内的 PNG 或 JPEG。") from None
        return self.predict(hires, im, None, source.size)

    def predict(self, x2, im, i, size):
        import torch

        import models as m
        from evaluate import dist, features, norm

        with self.lock:
            if im is None:
                result = super().case(i)
                result["img"] = encoded(x2)
            else:
                scores, ms, cam = self.pair.explain(im.astype("float32") / 255)
                result = dict(
                    id=i,
                    label=None if i is None else int(self.y[i]),
                    scores=scores,
                    ms=ms,
                    img=encoded(im),
                    cam=encode_heat(cam),
                )
            t0 = time.perf_counter()
            ft = features(x2[None])
            elapsed = 1000 * (time.perf_counter() - t0)
            raw, probs = self.v2.score(x2[None], ft)
            cg = m.compute_gradcam(self.v2.c, norm(x2), torch.device("cpu"))[0]
            distance = float(dist(x2[None], self.bank)[0])
            new = dict(
                raw=raw[:, 0].tolist(),
                scores=probs[:, 0].tolist(),
                img=encoded(x2),
                ms=[elapsed + self.v2.time[0], self.v2.time[1]],
                cam=encode_heat(cg),
            )
            low = bool(np.std(x2) < 6 or (size and (min(size) < 64 or max(size) > 2 * min(size))))
            result.update(new=new, distance=distance, low=low)
            return result


def serve(study, port=0, browser=True):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, typ="application/json", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf8")
            self.send_response(status)
            self.send_header("Content-Type", typ + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def valid(self):
            return self.headers.get("Host") == host and self.headers.get("Origin", url) == url

        def do_GET(self):
            if not self.valid():
                return self.reply({}, status=403)
            req = urlsplit(self.path)
            if req.path == "/":
                return self.reply((ROOT / "index.html").read_bytes(), "text/html")
            if req.path == "/info":
                return self.reply(study.info)
            if req.path == "/predict":
                try:
                    i = int(parse_qs(req.query)["id"][0])
                    if i not in study.index:
                        raise ValueError()
                except (KeyError, IndexError, ValueError):
                    return self.reply(dict(error="请输入 0 到 623 的测试编号"), status=400)
                return self.reply(study.case(i))
            self.reply({}, status=404)

        def do_POST(self):
            if not self.valid() or self.headers.get("X-Demo") != "1":
                return self.reply({}, status=403)
            if self.path == "/exit":
                self.reply({})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path != "/image":
                return self.reply({}, status=404)
            if not study.info["live"]:
                return self.reply(dict(error="回放模式不接受图片"), status=403)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 12 * 1024**2:
                    raise ValueError("请使用 12 MB 以内的图片")
                result = study.upload(self.rfile.read(size))
            except ValueError as exc:
                return self.reply(dict(error=str(exc)), status=400)
            self.reply(result)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host = "127.0.0.1:" + str(server.server_port)
    url = "http://" + host
    print("请使用浏览器打开", url, flush=True)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def start():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    missing = [str(f.relative_to(ROOT)) for f in ASSETS if not f.is_file()]
    if args.live and missing:
        parser.error("Missing files: " + ", ".join(missing) + ". Run python setup_demo.py first.")
    if args.replay or missing:
        print(
            "Saved scores only. For CPU inference run python setup_demo.py and python demo.py --live."
        )
        study = Scores()
    else:
        study = Live()
    serve(study, args.port, not args.no_browser)


if __name__ == "__main__":
    start()
