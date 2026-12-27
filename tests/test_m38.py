import unittest

import numpy as np

from scripts.m37_flight import arcs
from scripts.m38_agents import bridge, infer
from scripts.m38_report import hidden
from scripts.m38_small import detect
from scripts.m38_track import check_edges, extend


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(15)
        self.u = np.c_[50 + 3 * self.t, np.full(15, 50)]
        self.p = np.full((15, 12, 5), np.nan)
        self.p[:, 0] = np.c_[
            self.u[:, 0] - 15,
            np.full(15, 50),
            np.full(15, 50),
            np.full(15, 3),
            np.zeros(15),
        ]

    def test_local_ids(self):
        p = self.p.copy()
        p[7:] = p[7:, ::-1]
        a, s, _ = infer(self.t, self.u, p)
        self.assertGreater(a, 0)
        np.testing.assert_equal(s[:7], 0)
        np.testing.assert_equal(s[7:], 11)

    def test_free(self):
        p = self.p.copy()
        p[:] = np.nan
        q, s, v = infer(self.t, self.u, p)
        self.assertEqual(q, 0)
        np.testing.assert_equal(s, -1)
        np.testing.assert_equal(v, 0)

    def test_dynamic(self):
        with self.assertRaises(ValueError):
            infer(self.t[::-1], self.u, self.p)
        with self.assertRaises(ValueError):
            bridge(self.t, self.u, self.p)

    def test_gap(self):
        ends = self.u[[0, 1, -2, -1]].copy()
        a, k = bridge(self.t, ends, self.p)
        self.assertEqual(k, "carrier_gap")
        np.testing.assert_allclose(a, self.u[2:-2])
        ends[-1, 0] += 50
        self.assertIsNone(bridge(self.t, ends, self.p))

    def test_silence(self):
        a = np.full((50, 50), 90, np.uint8)
        mask = np.ones_like(a)
        self.assertFalse(detect(a, a, a, mask, 100).any())
        b = a.copy()
        b[25, 25] = 180
        np.testing.assert_equal(detect(a, b, a, mask, 100)[0, :2], [50, 150])

    def test_pass(self):
        a = np.zeros((15, 1, 5))
        a[:, 0, :2] = self.u
        a[:, 0, 2] = 80
        self.assertFalse(arcs(a))
        self.assertTrue(arcs(a, ground=True))

    def test_guard(self):
        b = self.u.astype(float)
        b[8:10] = np.nan
        b[10:] += 500
        y = b.copy()
        y[8:10] = self.u[8:10]
        s = np.full(15, "small")
        check_edges(b, y, s)
        np.testing.assert_equal(y, b)
        self.assertFalse(s[9])

    def test_protected(self):
        a = self.u.astype(float)
        a[6:] = np.nan
        src = np.full(15, "", dtype="U16")
        obs = np.c_[self.u, np.full(15, 45)][:, None]
        extend(a, src, self.t == 8, obs)
        np.testing.assert_equal(a[6:8], self.u[6:8])
        self.assertTrue(np.isnan(a[8:]).all())

    def test_masked(self):
        rows = [
            {
                "frame": i,
                "state": "visible",
                "x_px": x,
                "y_px": y,
                "window": 0,
                "diameter_px": 6,
            }
            for i, (x, y) in enumerate(self.u)
        ]
        rows[5]["x_px"] = 800
        self.assertEqual(hidden(rows, self.p)["agent"], 6)

    def test_turn(self):
        from scripts.m38_agents import turns

        y = self.u.astype(float)
        y[8:, 1] += np.arange(1, 8) * 11
        air = self.t < 7
        self.assertEqual(turns(y, self.p, air)[7], "possible_aerial_contact")
        self.assertEqual(
            turns(y, np.full_like(self.p, np.nan), air)[7], "turn_unattributed"
        )
        y[8:, 1] += 1000
        self.assertEqual(turns(y, self.p, air)[7], "")
