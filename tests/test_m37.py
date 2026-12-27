import unittest

import numpy as np

from scripts.m37_net import examples
from scripts.m37_people import associate
from scripts.m37_report import refs
from scripts.m37_sky import peaks
from scripts.m37_track import classify, coherent, cues, flights


class TestBallContext(unittest.TestCase):
    def test_motion(self):
        p = np.zeros((1, 12, 5))
        p[:, :, 2] = 50
        p[:, :, 3] = 3
        x = np.array([[[60.0, 0], [-60, 0]]])
        a = cues(x, p)
        self.assertGreater(a[0, 0], a[0, 1])
        np.testing.assert_equal(cues(x, p[:, :8]), 0)

    def test_people(self):
        p = associate([np.array([[i * 4.0, 100, 50]]) for i in range(4)])
        np.testing.assert_equal(p[3, 0], [12, 100, 50, 1, 0])

    def test_jump(self):
        x = np.c_[np.arange(21, dtype=float), np.ones(21)]
        x[11:, 0] += 25
        y = coherent(x)
        self.assertTrue(np.isnan(y[5:11]).all())
        np.testing.assert_equal(y[11:], x[11:])

    def test_arc(self):
        obs = np.zeros((35, 2, 5))
        t = np.arange(35)
        obs[:, 0] = np.c_[
            80 + 6 * t, np.round(25 + 0.21 * (t - 17) ** 2), np.full((35, 3), 40)
        ]
        obs[:, 0, 4] = 1
        obs[:, 1] = [12, 10, 90, 0, 1]
        obs[15, 0] = 0
        y, est = flights(obs)
        self.assertTrue(np.isnan(y[15]).all())
        np.testing.assert_allclose(est[15], [170, 26], atol=1)
        np.testing.assert_equal(y[17], obs[17, 0, :2])
        obs[:, :, 1] = 25
        self.assertTrue(np.isnan(flights(obs)[0]).all())

    def test_both_polarities(self):
        m = np.full((60, 60), 100, np.uint8)
        for v in (0, 230):
            a = m.copy()
            a[30, 30] = v
            q = peaks(a, m, m, m == 0)
            np.testing.assert_equal(q[0, [0, 1, 3, 4]], [30, 30, int(v == 0), 1])

    def test_gaps(self):
        x = np.c_[np.arange(28, dtype=float), np.ones(28)]
        x[6:8] = np.nan
        x[14:21] = np.nan
        x[27] = np.nan
        state, est = classify(x, np.zeros(28, bool), np.full((28, 32, 5), np.nan))
        self.assertEqual(state[7], "short_gap")
        np.testing.assert_equal(est[7], [7, 1])
        self.assertTrue(np.isnan(est[14:]).all())

    def test_states(self):
        x = np.c_[np.arange(20, dtype=float), np.zeros(20)]
        p = np.c_[x, np.ones(20) * 50, np.ones(20), np.zeros(20)][:, None]
        x[11:, 0] += 10 * np.arange(1, 10)
        air = np.arange(20) >= 14
        s, _ = classify(x, air, p)
        self.assertEqual(s[6], "possible_carry")
        self.assertEqual(s[10], "possible_contact")
        self.assertEqual(s[14], "possible_flight")

    def test_reserve(self):
        with self.assertRaises(ValueError):
            next(examples("118577"))
        self.assertEqual(
            [int(r["frame"]) for r in refs("118577")],
            [i * 150 + j for i in range(1, 40) for j in range(-5, 6)],
        )
