import unittest

import numpy as np

from scripts.m314_audit import conservative
from scripts.m314_run import profile, source_index
from scripts.m314_score import classify, invert, reference


class TestTransfer(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(source_index(0, False), 750)
        self.assertEqual(source_index(749, False), 1499)
        ix = [source_index(i, True) for i in range(750)]
        self.assertEqual(len(set(ix)), 750)
        self.assertLessEqual(
            max(abs(j - 29.97 * i / 25) for i, j in enumerate(ix)), 0.50001
        )
        self.assertLess(ix[-1], 900)

    def test_inverse(self):
        for drone in (True, False):
            w, h, width, pad = profile(drone)
            xy = np.array([[0, 0], [w - 1, h - 1], [w / 2, h / 2]])
            inside = (xy + 0.5) * [width / w, 1000 / h] - 0.5 + [pad, 0]
            np.testing.assert_allclose(invert(inside, drone), xy, atol=1e-8)

    def test_missing(self):
        self.assertEqual(classify(np.array([1, 2]), None)[0], "unrated")
        self.assertEqual(classify(np.full(2, np.nan), None)[0], "empty")
        with self.assertRaises(ValueError):
            classify(np.array([1, np.nan]), None)

    def test_tolerance(self):
        self.assertEqual(classify(np.array([3, 4]), [0, 0, 5, "a"]), ("hit", 1))
        self.assertEqual(classify(np.array([4, 4]), [0, 0, 5, "a"])[0], "wrong")

    def test_quarantine(self):
        b = {"state": "visual", "source": "verified", "x_px": "3000", "y_px": "500"}
        self.assertTrue(np.isfinite(conservative(b, False)).all())
        for patch in [
            {"source": "local"},
            {"source": "background"},
            {"state": "estimated"},
            {"x_px": "100"},
        ]:
            self.assertTrue(np.isnan(conservative(b | patch, False)).all())

    def test_manual_grid(self):
        a = [r for m in ["118576", "118577", "128057"] for r in reference(m).values()]
        self.assertEqual(sum(r[-1] == "grid" for r in a), 48)
        self.assertEqual(sum(r[-1] == "directed" for r in a), 36)


class TestBroadcast(unittest.TestCase):
    def test_conflicting_boxes(self):
        from scripts.m314_broadcast import refs

        box = {"frame": "9", "x": "50", "y": "60", "w": "9", "h": "10"}
        self.assertEqual(refs([box, box]), {})
        self.assertEqual(refs([box])[9][:3], (54.5, 65, 9.5))

    def test_broadcast_mapping(self):
        from scripts.m314_broadcast import convert

        np.testing.assert_allclose(
            convert(np.array([2360 + 888.5, 499.5])), [959.5, 539.5]
        )
