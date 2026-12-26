import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.m32_eval import reference, score
from scripts.m33_guard import recover
from scripts.m33_temporal import chunks, decode, refine, support


class Evaluation(unittest.TestCase):
    def test_separate(self):
        frames = []
        for part, n in [("reference", 320), ("check", 200), ("final", 200)]:
            rows = reference(Path(f"docs/m32-{part}.csv"))
            self.assertEqual(len(rows), n)
            frames.extend(int(r["frame"]) for r in rows)
        self.assertEqual(len(set(frames)), 720)
        self.assertTrue(all(0 <= t < 6000 for t in frames))

    def test_incomplete(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "labels.csv"
            file.write_text(
                Path("docs/m32-final.csv").read_text().splitlines()[0] + "\n"
            )
            with self.assertRaises(ValueError):
                reference(file)

    def test_score(self):
        rows = [
            {"frame": t, "state": s, "x_px": 0, "y_px": 0, "diameter_px": 5}
            for t, s in enumerate(["visible"] * 3 + ["uncertain", "hidden", "outside"])
        ]
        m = score(
            rows,
            np.array(
                [[6, 0], [np.nan, np.nan], [3, 4], [0, 0], [2, 5], [np.nan, np.nan]]
            ),
        )
        self.assertEqual(
            [
                m[k]
                for k in [
                    "hits",
                    "wrong",
                    "abstained_visible",
                    "false_on_negative",
                    "uncertain",
                ]
            ],
            [1] * 5,
        )
        self.assertEqual(m["f1"], 0.3333)
        self.assertEqual(m["median_recovery_ms"], 80)
        self.assertEqual(m["false_frames_per_negative_minute"], 750)
        self.assertIsNone(score(rows[:3], np.full((3, 2), np.nan))["precision"])


class Temporal(unittest.TestCase):
    def setUp(self):
        self.y = np.column_stack((np.arange(10) * 3.0, np.zeros(10)))
        self.x = np.full_like(self.y, np.nan)
        self.x[:2] = self.y[:2]

    def test_motion(self):
        xy = self.y[:, None, :].copy()
        s = np.full((10, 1), 60.0)
        self.assertGreater(support(xy, s, 2)[4, 0], 0.99)
        xy[4] += 20
        self.assertLess(support(xy, s, 2)[4, 0], 0.01)

    def test_blank(self):
        xy = self.y[:, None, :].copy()
        s = np.zeros((10, 1))
        self.assertTrue((decode(xy, s) == -1).all())
        s[:4] = s[6:] = 100
        idx = decode(xy, s)
        self.assertTrue((idx[4:6] == -1).all())
        self.assertTrue((refine(xy, s, idx)[4:6] == -1).all())
        xy[6:] += 300
        self.assertEqual(len(chunks(xy, idx)), 2)

    def test_no_bootstrap(self):
        self.assertEqual(
            np.flatnonzero(recover(self.x, self.y)).tolist(), [2, 3, 4, 5, 6]
        )
        self.assertTrue(
            np.array_equal(
                recover(self.x[::-1], self.y[::-1])[::-1], recover(self.x, self.y)
            )
        )
        self.x[0] = np.nan
        self.assertFalse(recover(self.x, self.y).any())

    def test_disagreement(self):
        self.x[2] = 100
        self.assertFalse(recover(self.x, self.y).any())

    def test_gap_speed_acceleration(self):
        for jump in (np.nan, 40, 9):
            with self.subTest(jump=jump):
                model = self.y.copy()
                model[2:, 0] += jump
                self.assertFalse(recover(self.x, model).any())
