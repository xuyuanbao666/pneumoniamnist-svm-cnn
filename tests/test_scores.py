"""Check the public numeric artifacts without downloading images or installing PyTorch."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from demo import Scores
from fetch_study_data import fetch
from verify_study import stats

ROOT = Path(__file__).resolve().parents[1]


class ResultsTest(unittest.TestCase):
    def test_all_36_experiments(self):
        d = ROOT / "results"
        with np.load(d / "split.npz", allow_pickle=False) as split:
            indices = split["test"]
            y = split["test_y"][indices]
            np.testing.assert_array_equal(np.bincount(y), [234, 387])
            train = set(split["train"].tolist())
        cases = set()
        with (d / "metrics.csv").open(encoding="utf-8-sig") as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 108)
        for row in rows:
            name = row["run"]
            cases.add((name, row["policy"]))
            with np.load(d / (name + ".npz")) as saved:
                scores = saved["test"][indices]
            actual = stats(y, scores, float(row["t"]))
            for field, c in [
                ("fp", "fp"),
                ("fn", "fn"),
                ("acc", "accuracy"),
                ("sens", "sensitivity"),
                ("spec", "specificity"),
                ("auc", "auc_roc"),
            ]:
                self.assertAlmostEqual(actual[field], float(row[c]), places=7, msg=f"{name} {c}")
        expected = set()
        for seed in [42, 123, 2026]:
            previous = set()
            for ratio, size in [
                (5, 234),
                (10, 469),
                (25, 1172),
                (50, 2345),
                (75, 3518),
                (100, 4690),
            ]:
                subsets = []
                for model in ("SVM", "Full"):
                    name = f"{model}_{ratio}_{seed}"
                    for policy in ("default", "high", "youden"):
                        expected.add((name, policy))
                    with np.load(d / (name + ".npz")) as a:
                        indices = set(a["train_ids"].tolist())
                    self.assertEqual(len(indices), size)
                    self.assertTrue(previous < indices <= train)
                    subsets.append(indices)
                self.assertEqual(*subsets)
                previous = subsets[0]
        self.assertEqual(cases, expected)

    def test_seed42_replay(self):
        db = Scores()
        self.assertFalse(db.info["live"])
        self.assertEqual(len(db.info["ids"]), 621)
        self.assertEqual(set(db.index), set(range(624)))
        self.assertEqual([db.case(n)["label"] for n in [83, 88]], [0, 1])
        for i, j in ((311, 170), (401, 302), (538, 440)):
            self.assertEqual(db.case(i)["new"], db.case(j)["new"])
        y = np.array(db.info["y"])
        for t, counts in [(0.50, (65, 1)), (0.79, (41, 7)), (0.44, (70, 0))]:
            a = stats(y, db.scores[1], t)
            self.assertEqual((a["fp"], a["fn"]), counts)
        for i, counts in enumerate([(37, 21), (31, 13)]):
            a = stats(y, db.prob[i], db.info["tuned"][i])
            self.assertEqual((a["fp"], a["fn"]), counts)

    def test_supplemental_runs(self):
        root = ROOT / "upgrade"
        for seed in (42, 123, 2026):
            meta = json.loads((root / f"{seed}_fit.json").read_text())
            self.assertEqual(len(meta["CNN"]["history"]["val_auc"]), 25)
            self.assertEqual(len(meta["SVM"]["grid"]), 4)
            with np.load(root / f"{seed}_internal.npz") as data:
                for j, model in enumerate(["SVM", "CNN"]):
                    self.assertEqual(meta[model]["tau"], data["ts"][j])
                    self.assertGreaterEqual(meta[model]["threshold_sensitivity"], 0.95)
        with np.load(root / "SZ_negative.npz") as d:
            self.assertEqual(len(d["ids"]), 44)
            self.assertEqual([int(np.sum(scores >= 0.5)) for scores in d["original"]], [23, 25])
            self.assertEqual(
                [
                    int(np.sum(scores >= t))
                    for scores, t in zip(d["scores"], Scores().info["tuned"])
                ],
                [4, 1],
            )

    def test_hash_guard(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "preexisting.pt"
            file.write_bytes(b"unchanged")
            with self.assertRaises(ValueError):
                fetch(file, "https://example.invalid", "0" * 64)
            self.assertEqual(file.read_bytes(), b"unchanged")


if __name__ == "__main__":
    unittest.main()
