import unittest

import numpy as np

from scripts.m313_compare import classify, oldpoint
from scripts.m313_model import split
from scripts.m313_native import EXTRA, FILES, proposals
from scripts.m313_track import adaptive, decode, estimates, refine
from scripts.m313_view import windows


class BallTest(unittest.TestCase):
    def test_split(self):
        for m in FILES:
            self.assertEqual(set(split(m)), set(FILES) - {m})
            self.assertFalse(set(split(m)) & set(EXTRA))
        with self.assertRaises(ValueError):
            split(next(iter(EXTRA)))

    def test_empty(self):
        mid = np.zeros((130, 200), np.uint8)
        self.assertFalse(proposals(mid, mid, mid)[0].any())
        x = np.zeros((25, 3, 2))
        np.testing.assert_equal(decode(x, np.zeros((25, 3))), -1)

    def test_peak(self):
        blank = np.zeros((120, 150), np.uint8)
        a = blank.copy()
        a[60:65, 80:85] = 200
        p = proposals(a, blank, blank)[0]
        self.assertLessEqual(np.linalg.norm(p[0] - [82, 62]), 2)

    def test_arc(self):
        t = np.arange(35)
        x = np.zeros((35, 2, 2))
        x[:, 0] = np.c_[t * 6, 100 + 0.2 * (t - 17) ** 2]
        x[:, 1] = np.c_[500 + (-1.0) ** t * 100, t]
        p = np.full((35, 2), 0.75)
        p[16:19, 0] = 0
        j = decode(x, p)
        self.assertTrue(np.all(j[16:19] == -1))
        self.assertEqual(np.sum(j == 0), 32)

    def test_imputation(self):
        a = np.full((9, 32, 5), np.nan)
        y = np.column_stack([np.arange(9) * 3.0, np.arange(9) * 2.0])
        truth = y.copy()
        y[3:6] = np.nan
        est, why = estimates(y, a)
        np.testing.assert_allclose(est[3:6], truth[3:6])
        self.assertTrue(np.isnan(est[np.isfinite(y)]).all())
        self.assertEqual(why[4], "motion_gap")
        y[2] = np.nan
        self.assertTrue(np.isnan(estimates(y, a)[0]).all())

    def test_weak(self):
        t = np.arange(22)
        x = np.c_[t * 3, t * 2][:, None, :].astype(float)
        j = np.zeros(22, int)
        j[9] = -1
        p = np.ones((22, 1))
        p[9] = 0.04
        self.assertEqual(refine(x, p, j)[9], 0)
        x[9] += 30
        self.assertEqual(refine(x, p, j)[9], -1)

    def test_compact(self):
        f = np.zeros((1, 3, 13))
        f[0, 0, 8] = 20
        np.testing.assert_allclose(
            adaptive(f, np.array([[0.5, 0.5, 0]])), [[0.56, 0.44, 0]]
        )

    def test_geometry(self):
        x = oldpoint({"x_px": "2047.5", "y_px": "538.5"})
        np.testing.assert_allclose(x, [3249.5, 499.5])
        self.assertEqual(classify(x, x, 4), "hit")
        self.assertEqual(classify(x + 100, x, 4), "wrong")
        self.assertEqual(classify(np.full(2, np.nan), x, 4), "empty")

    def test_video(self):
        block = [{"old": "empty", "new": "empty"} for _ in range(750)]
        for r in block[-32:]:
            r["new"] = "hit"
        (a, n, _), (b, l, _) = windows(block)
        self.assertEqual(a, 718)
        self.assertTrue(a >= b + l or b >= a + n)
