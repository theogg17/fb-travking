import unittest

import numpy as np

from scripts.m36_features import DEV, TEST, TRAIN, motion, visual
from scripts.m36_model import examples
from scripts.m36_report import groups
from scripts.m36_track import start, supplement


class TestSequence(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((18, 2, 2), float)
        self.x[:, 0, 0] = 10 + 4 * np.arange(18)
        self.x[:, 0, 1] = 20
        self.ok = self.x[:, :, 0] > 0
        self.ctx = motion(self.x, self.ok, np.zeros((18, 2, 58)))
        self.p = self.ok.astype(float) * 0.8

    def test_symmetric(self):
        self.assertEqual(self.ctx.shape, (18, 2, 42))
        self.assertAlmostEqual(self.ctx[8, 0, 25], 1.0)
        self.assertFalse(self.ctx[:, 1].any())
        self.assertFalse(self.ctx[0].any())
        rev = motion(self.x[::-1], self.ok[::-1], np.zeros((18, 2, 58)))
        np.testing.assert_allclose(self.ctx, rev[::-1])

    def test_clutter(self):
        z = start(self.x, self.p, self.ctx, np.zeros_like(self.p))
        np.testing.assert_equal(z, self.x[:, 0])
        self.assertTrue(
            np.isnan(start(self.x, self.p, self.ctx, np.ones_like(self.p))).all()
        )

    def test_reject(self):
        self.p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            start(self.x, self.p, self.ctx, np.zeros_like(self.p))

    def test_missing(self):
        z = self.x[:, 0].copy()
        z[4] = np.nan
        b = np.full_like(z, np.nan)
        b[14] = [150, 200]
        y = supplement(b, self.x, z)
        np.testing.assert_equal(y[14], b[14])
        np.testing.assert_equal(y[4], self.x[4, 0])
        self.assertTrue(np.isnan(supplement(b, np.zeros_like(self.x), z)[4]).all())

    def test_appearance(self):
        f = visual(np.zeros((2, 3456), dtype="uint8"))
        self.assertEqual(f.shape, (2, 58))
        self.assertTrue(np.isfinite(f).all())

    def test_split(self):
        for m in (*DEV, TEST):
            self.assertNotIn(m, TRAIN)
            with self.assertRaises(ValueError):
                examples(m)
        rows = groups(TEST)[0]
        self.assertEqual(len(rows), 429)
        self.assertEqual(sum(r["state"] == "visible" for r in rows), 75)
