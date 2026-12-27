import unittest

import numpy as np

from scripts.m311_export import verify
from scripts.m311_paths import build
from scripts.m311_select import bridge_one, elongated, reject_background, trim


class PathTest(unittest.TestCase):
    def test_crossing(self):
        t = np.arange(23)
        v = np.zeros((len(t), 2, 4))
        v[:, :, 2] = 100
        v[:, :, 1] = 30
        v[:, 0, 0] = 50 + 5 * t
        v[:, 1, 0] = 160 - 5 * t
        found = list(build(v))
        self.assertGreaterEqual(len(found), 2)
        np.testing.assert_array_equal(
            np.sort([p[-1, 1] - p[0, 1] for p in found[:2]]), [-110, 110]
        )

    def test_apex(self):
        t = np.arange(25)
        v = np.zeros((len(t), 1, 4))
        v[:, 0, :3] = np.c_[50 + 2 * t, 40 + 0.3 * (t - 12) ** 2, 100 + 0 * t]
        v[13, 0, 2] = 0
        a = next(iter(build(v)))
        self.assertNotIn(13, a[:, 0])
        self.assertGreater(np.ptp(a[:, 0]), 20)

    def test_gap(self):
        p = np.zeros((2, 6))
        y = np.array([[20.0, 20], [np.nan, np.nan], [32, 20]])
        pool = np.zeros((3, 1, 4))
        pool[1, 0, :3] = [27, 20, 90]
        idx = np.array([0, -1, 1])
        air = np.ones(3, bool)
        block = np.zeros(3, bool)
        for forbidden, quality, different in [
            (True, 90, False),
            (False, 1, False),
            (False, 90, True),
            (False, 90, False),
        ]:
            block[1] = forbidden
            pool[1, 0, 2] = quality
            p[1, 0] = different
            out = bridge_one(y, idx, air, p, pool, block)
            self.assertEqual(
                out[1], -1 if forbidden or quality < 42 or different else 0
            )
        np.testing.assert_equal(y[1], [27, 20])

    def test_no_teleport(self):
        b = np.array([[10.0, 15], [np.nan, np.nan], [14, 15]])
        y = b.copy()
        y[1] = [980, 100]
        trim(b, y, np.array([-1, 0, -1]))
        np.testing.assert_equal(y, b)

    def test_background_requires_conflict(self):
        b = np.ones((32, 2))
        old = np.ones((32, 6))
        y = b.copy()
        ids = np.full(32, -1)
        protected = np.zeros(32, bool)
        protected[-1] = True
        self.assertFalse(reject_background(b, y, ids, old, protected).any())
        ids[:6] = 1
        mask = reject_background(b, y, ids, old, protected)
        self.assertEqual(mask.sum(), 25)
        self.assertFalse(mask[-1])

    def test_elongation(self):
        y = np.zeros((2, 33, 33))
        y[:, 13:20, 13:20] = 200
        y[1, 16:, 15:18] = 200
        self.assertLess(elongated(y)[0], elongated(y)[1])

    def test_fake_peak(self):
        b = np.full((1, 2), np.nan)
        z = {
            "base": b,
            "idx": np.array([-1]),
            "support": np.array([0]),
            "selected": np.ones((1, 2)),
            "protected": np.zeros(1, bool),
        }
        with self.assertRaises(ValueError):
            verify(b, None, np.zeros((1, 1, 4)), z)
