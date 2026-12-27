import unittest

import numpy as np

from scripts.m39_appearance import body
from scripts.m39_export import clear
from scripts.m39_review import conflicts, revise, screen


class TestReview(unittest.TestCase):
    def setUp(self):
        self.y = np.c_[100 + 3 * np.arange(24), np.full(24, 70)].astype(float)
        self.x = self.y[:, None].copy()
        self.p = np.full((24, 1), 0.85)
        self.air = np.zeros(24, bool)
        self.small = np.zeros((24, 1, 3))

    def solve(self, b):
        return revise(b, self.air, self.x, self.x, self.p, self.small, True)

    def test_forward(self):
        a = self.y.copy()
        a[15:, 0] += 200
        z, t = self.solve(a)
        np.testing.assert_equal(z, self.y)
        self.assertTrue((t[15:] == "forward").all())

    def test_backward(self):
        a = self.y.copy()
        a[:6, 0] += 200
        z, t = self.solve(a)
        np.testing.assert_equal(z, self.y)
        self.assertTrue((t[:6] == "backward").all())

    def test_both(self):
        a = self.y.copy()
        a[7:12, 0] += 30
        z, t = self.solve(a)
        np.testing.assert_equal(z, self.y)
        self.assertTrue((t[7:12] == "two_sided").all())

    def test_no_displaced_jump(self):
        a = self.y.copy()
        a[8:, 0] += 200
        self.x[17:] = 0
        z, _ = self.solve(a)
        np.testing.assert_equal(z, a)

    def test_air(self):
        a = self.y.copy()
        a[14:, 0] += 200
        self.air[15] = True
        z, _ = self.solve(a)
        np.testing.assert_equal(z, a)

    def test_absence(self):
        a = self.y.copy()
        a[14:, 0] += 200
        self.x[:] = 0
        z, _ = self.solve(a)
        np.testing.assert_equal(z, a)

    def test_gap(self):
        a = self.y.copy()
        a[10:12] = np.nan
        a[12:, 0] += 500
        self.assertEqual(conflicts(a), [(9, 12)])
        a[12] = np.nan
        self.assertFalse(conflicts(a))

    def test_column(self):
        crop = np.zeros((160, 64, 3), np.uint8)
        crop[:, :, 1] = 160
        np.testing.assert_equal(body(crop), [0, 0, 0])
        crop[:75, 24:38] = 180
        self.assertGreater(body(crop)[0], 0.9)
        self.assertEqual(body(crop)[1], 0)

    def test_preserve_smooth_carry(self):
        features = np.tile([0.8, 0.01, 0.17], (24, 1))
        tags = np.full(24, "")
        removed, watch = screen(self.y, self.air, features, tags)
        self.assertFalse(removed.any())
        self.assertTrue(watch.all())
        features[:, 1] = 0.8
        self.assertTrue(screen(self.y, self.air, features, tags)[0].all())
        self.air[5] = True
        self.assertFalse(screen(self.y, self.air, features, tags)[0].any())

    def test_invalidation(self):
        r = {
            "x_px": 42,
            "source": "small",
            "actor_slot": 4,
            "turn": "possible_touch",
            "estimated_y_px": 7,
        }
        clear(r)
        self.assertEqual(r["projection"], "blocked")
        self.assertFalse(
            any(
                r[k] for k in ["x_px", "source", "actor_slot", "turn", "estimated_y_px"]
            )
        )
