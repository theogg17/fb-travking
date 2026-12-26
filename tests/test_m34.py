import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.check117092 import digest
from scripts.m34_crops import crops
from scripts.m34_paths import combine, graph, methods
from scripts.m34_report import external_rows, external_track
from scripts.m34_run import PICK, pending, run
from scripts.m34_visual import augment, features, train


class VisualTests(unittest.TestCase):
    def test_crop_edges_and_offsets(self):
        y = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
        uv = np.full((24, 24), 127, np.uint8)
        out = crops([y, uv, uv], np.array([[24, 344], [0, 320]]))
        self.assertEqual(out.shape, (2, 3456))
        np.testing.assert_array_equal(out[0, :2304], y.ravel())
        self.assertEqual(out[1, 0], y[0, 0])
        self.assertTrue(np.all(out[:, 2304:] == 127))

    def test_uniform_patch(self):
        f = features(np.full((2, 3456), 130, np.uint8))
        self.assertEqual(f.shape, (2, 52))
        self.assertTrue((f == 0).all())

    def test_fixed_augmentation(self):
        p = np.arange(3456 * 3, dtype=np.uint8).reshape(3, -1)
        y = np.array([True, False, False])
        a, b = augment(p, y)
        x, z = augment(p, y)
        self.assertEqual(b.sum(), 7)
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, z)

    def test_reject_evaluation_as_training(self):
        with (
            patch.object(Path, "read_text", return_value='{"match":"117093"}'),
            self.assertRaises(ValueError),
        ):
            train()


class PathsTests(unittest.TestCase):
    def test_competing_branches(self):
        x = np.array([[[i * 4, 40], [i * 4, 600]] for i in range(15)], float)
        s = np.ones((15, 2))
        s[4, 0] = -999
        e = graph(x, s)
        self.assertTrue((e[:, 0] % 2 == e[:, 1] % 2).all())
        self.assertTrue((e[:, 4] <= 4).all())
        self.assertFalse((e[:, :2] == 8).any())
        self.assertTrue(((e[:, 0] == 6) & (e[:, 1] == 10)).any())
        both = combine(e, s)
        self.assertTrue((both[7] > 0).all())
        self.assertEqual(both[4, 0], 0)
        np.testing.assert_allclose(
            both, combine(graph(x[::-1], s[::-1]), s[::-1])[::-1]
        )

    def test_empty_frames(self):
        x = np.zeros((16, 2, 2))
        s = np.full((16, 2), -999.0)
        outputs = list(methods(x, s, np.zeros_like(s)))
        self.assertEqual(len(outputs), 11)
        self.assertTrue(all((idx == -1).all() for _, _, idx in outputs))

    def test_bad_probability(self):
        with self.assertRaises(ValueError):
            next(methods(np.zeros((8, 2, 2)), np.ones((8, 2)), np.full((8, 2), np.nan)))


class ReleaseTests(unittest.TestCase):
    def test_validation_split(self):
        rows = external_rows()
        self.assertEqual(len(rows), 220)
        self.assertEqual(sum(r["state"] == "visible" for r in rows), 108)
        self.assertEqual(len({r["frame"] for r in rows}), 220)

    def test_foreign_clock(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict("scripts.m34_report.CONFIG", {"117093": ("", 1, 88110)}),
        ):
            path = Path(tmp) / "sample.csv"
            for pts in [88110, 0]:
                with path.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(
                        [
                            "frame",
                            "ms",
                            "pts",
                            "time_base",
                            "state",
                            "x_px",
                            "y_px",
                            "score_raw",
                        ]
                    )
                    w.writerow([0, 0, pts, "1/90000", "candidate", 2000, 300, 12])
                if pts:
                    np.testing.assert_equal(external_track(path), [[2000, 300]])
                else:
                    with self.assertRaises(ValueError):
                        external_track(path)

    def test_resume_integrity(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            path = dest / "old.csv"
            path.write_text("original")
            expected = {"old": digest(path), "new": "missing"}
            self.assertEqual(pending(dest, expected), {"new"})
            path.write_text("broken")
            with self.assertRaises(ValueError):
                pending(dest, expected)
            self.assertEqual(path.read_text(), "broken")
            with self.assertRaises(ValueError):
                run("118575", dest)

    def test_report_accounting(self):
        doc = json.loads(Path("docs/m34-results.json").read_text())
        self.assertEqual(doc["selected"], PICK)
        for match in ("117092", "117093"):
            a = doc[match]
            for m in a["methods"].values():
                self.assertEqual(
                    m["hits"] + m["wrong"] + m["abstained_visible"], a["visible"]
                )
                self.assertLessEqual(m["hits"], a["shortlist"])
                self.assertIsNone(m["false_frames_per_negative_minute"])
