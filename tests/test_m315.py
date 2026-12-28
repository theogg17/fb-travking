import unittest

import numpy as np

from scripts.m315_export import outside
from scripts.m315_features import describe, motion
from scripts.m315_freeze import selected
from scripts.m315_model import PANO, TEST, TRAIN, choose, development, fit, sample


class TestTransferBall(unittest.TestCase):
    def test_partition(self):
        self.assertFalse(set(TRAIN) & set(TEST + PANO))
        for m in TEST + PANO:
            with self.assertRaises(ValueError):
                sample(m)
            with self.assertRaises(ValueError):
                fit({m: None})
        for m in TEST:
            with self.assertRaises(ValueError):
                development(m)

    def test_domain(self):
        self.assertEqual(selected("SNMOT-999"), "appearance")
        self.assertEqual(selected("D_123"), "safe")
        self.assertEqual(selected("123456"), "safe")

    def test_linear(self):
        xy = np.zeros((12, 16, 2), dtype="f")
        xy[:, 0, 0] = 100 + np.arange(12) * 6
        a = motion(xy)
        np.testing.assert_allclose(a[2:-2, 0, 0], 0)
        np.testing.assert_allclose(a[2:-2, 0, 1], 6)
        self.assertEqual(a[0, 0, 0], 80)

    def test_flat(self):
        f = np.zeros((6, 16, 129), dtype="f")
        self.assertTrue(np.isfinite(describe(f)).all())
        self.assertEqual(describe(f).shape, (6, 16, 159))
        before = describe(f)
        f[:, :, :2] = 17
        np.testing.assert_array_equal(describe(f), before)

    def test_policy(self):
        xy = np.zeros((20, 16, 2), dtype="f")
        xy[:, 0, 0] = 100 + np.arange(20) * 5
        p = np.zeros((20, 16))
        p[:, 0] = 0.96
        aux = {"ctx": np.zeros_like(p), "final": np.full(20, -1)}
        np.testing.assert_array_equal(choose(xy, p, p, aux)["safe"], 0)
        aux["ctx"][:] = 1
        np.testing.assert_array_equal(choose(xy, p * 0, p * 0, aux)["safe"], -1)
        xy[:, 0, 0] = 100
        np.testing.assert_array_equal(choose(xy, p, p, aux)["safe"], -1)

    def test_boundary(self):
        quad = [[0, 0], [100, 0], [100, 100], [0, 100]]
        self.assertFalse(outside((10, 105), quad, 5))
        self.assertTrue(outside((10, 106), quad, 5))
        with self.assertRaises(ValueError):
            outside((1, 1), quad[::-2], 5)
