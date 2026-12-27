import unittest

import numpy as np

from scripts.m312_score import FILES, box, status, summary
from scripts.m312_signal import contrast
from scripts.m312_view import choose


class ExternalTest(unittest.TestCase):
    def test_geometry(self):
        g, d = box(10, 3245, 495, 10)
        np.testing.assert_allclose(g, [2047.5, 538.5])
        self.assertAlmostEqual(d, (4096 / 650 + 6.3) / 2)

    def test_invalid(self):
        for x in [-1, 6499, np.nan]:
            with self.assertRaises(ValueError):
                box(5, x, 10, 5)

    def test_boundary(self):
        g = np.zeros(2)
        self.assertEqual(status(np.array([3.0, 4.0]), g, 5), ("hit", 1.0))
        self.assertEqual(status(np.array([3.0, 4.0]), g, 4), ("wrong", 1.25))
        self.assertEqual(status(np.full(2, np.nan), g, 4), ("empty", None))
        with self.assertRaises(ValueError):
            status(np.array([np.nan, 4]), g, 4)

    def test_no_concatenation(self):
        records = [
            {
                "clip": m,
                "old": "hit",
                "new": "wrong",
                "old_error": 0.5,
                "new_error": 1.8,
            }
            for m in FILES
            for _ in range(2)
        ]
        out = summary(records)
        self.assertEqual(out["new_max_wrong"], 2)
        self.assertEqual(out["old_half"], 12)
        self.assertEqual(out["new_double"], 12)
        self.assertEqual(out["lost"], 12)

    def test_video_selection(self):
        data = [
            {"old": "empty", "new": "wrong" if i < 25 else "empty"} for i in range(750)
        ]
        for i in range(700, 750):
            data[i]["new"] = "hit"
        self.assertEqual([a for a, _, _ in choose(data)], [700, 0])

    def test_local_signal(self):
        patch = np.full((60, 60), 100, np.uint8)
        self.assertEqual(contrast(patch, 30, 30, 8), 0)
        patch[27:34, 27:34] = 145
        self.assertEqual(contrast(patch, 30, 30, 8), 45)
