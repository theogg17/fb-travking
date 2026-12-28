import unittest

import numpy as np

from scripts.m3138_fit import fit
from scripts.m3138_fresh import VIDEOS
from scripts.m3138_merge import combine, tracks, verify
from scripts.m3138_portable import export, prepare
from scripts.m3138_regions import ALL, features
from scripts.m3138_report import kinds, speed
from scripts.m3138_slow import slow_peaks, tiles


class TestRefinement(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((25, 98, 2))
        self.p = np.zeros((25, 98))

    def test_empty(self):
        np.testing.assert_equal(combine(self.x, self.p), -1)
        self.assertEqual(tiles(np.full((20, 2, 2), np.nan)), [])

    def test_priorities(self):
        self.x[:, :2] = 300
        self.p[:, :2] = 0.8
        np.testing.assert_equal(combine(self.x, self.p), 0)
        self.p[:, 0] = 0.2
        np.testing.assert_equal(combine(self.x, self.p), 1)
        np.testing.assert_equal(combine(self.x, self.p, legacy=False), -1)

    def test_bad_jump(self):
        z = np.array([[100, 200]] * 6 + [[1500, 250]] * 4)
        self.assertEqual(len(tracks(z)), 2)
        self.assertEqual(verify(z, np.ones(10), 0.4).sum(), 6)

    def test_static_needs_support(self):
        self.x[:, 66] = 300
        self.p[:, 66] = 1
        np.testing.assert_equal(combine(self.x, self.p), -1)
        self.x[:8, 0] = 301
        self.p[:8, 0] = 0.99
        np.testing.assert_equal(combine(self.x, self.p)[8:], 66)
        self.x[:, 66] = 700
        np.testing.assert_equal(combine(self.x, self.p)[8:], -1)

    def test_line(self):
        bg = np.zeros((300, 400), np.uint8)
        bg[145:148, :] = 115
        self.assertEqual(len(slow_peaks(bg, bg)), 0)
        mid = bg.copy()
        mid[143:151, 210:217] = 195
        self.assertLess(np.linalg.norm(slow_peaks(mid, bg)[0, :2] - [213, 147]), 5)

    def test_color(self):
        y = np.zeros((200, 300), np.uint8)
        c = np.zeros((100, 150), np.uint8)
        f = features(np.array([[100, 100]]), [y, c, c], y, y)
        self.assertEqual(f.shape, (1, 197))

    def test_partial(self):
        with self.assertRaises(ValueError):
            prepare(None, [{"frame": 0, "ms": 0, "x_px": "4", "y_px": ""}] * 750)

    def test_clock(self):
        with self.assertRaises(ValueError):
            prepare(None, [{"frame": 1, "ms": 0}] * 750)

    def test_split(self):
        self.assertFalse({p.stem for p in VIDEOS} & set(ALL))
        with self.assertRaises(ValueError):
            fit({"validation": None}, None)

    def test_speed(self):
        g = np.c_[np.arange(20) * 0.5, np.ones(20)]
        np.testing.assert_allclose(speed(g), 0.5)
        np.testing.assert_equal(kinds(g, g, np.ones(20)), np.array(["hit"] * 20))

    def test_no_fabrication(self):
        rows = export(self.x, self.p, combine(self.x, self.p))
        self.assertTrue(
            all(
                r["x_px"] == r["y_px"] == "" and r["projection"] == "blocked"
                for r in rows
            )
        )
