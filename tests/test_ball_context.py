import unittest

import numpy as np

from scripts.ball_context import context
from scripts.ball_context_eval import occlusion


class TestContext(unittest.TestCase):
    def test_direction(self):
        ball = np.array([[[5.0, 0], [-5.0, 0]]])
        feet = np.zeros((1, 12, 2))
        v = np.zeros_like(feet)
        v[:, :, 0] = 1
        near, density, approach, block = context(ball, feet, v)[0].T
        self.assertEqual(near[0], near[1])
        self.assertEqual(density[0], density[1])
        self.assertGreater(approach[0], approach[1])
        self.assertGreater(block[0], block[1])

    def test_missing(self):
        feet = np.full((1, 10, 2), np.nan)
        a = context(np.zeros((1, 1, 2)), feet, np.zeros_like(feet))
        self.assertTrue((a == 0).all())

    def test_hidden(self):
        rows = [
            {
                "frame": i,
                "state": "visible",
                "x_px": 10 + i,
                "y_px": 20,
                "diameter_px": 1,
                "window": 0,
                "group": "a",
            }
            for i in (0, 1, 2, 3, 8)
        ]
        players = [
            {
                "detections": [
                    {"role": "player", "track_id": 1, "xyxy_px": [8 + i, 0, 12 + i, 20]}
                ]
            }
            for i in range(9)
        ]
        self.assertEqual(
            occlusion(rows, players, 5)["all"]["within_one_diameter"], [0, 1, 1, 1]
        )
        rows[-1]["window"] = 1
        self.assertEqual(occlusion(rows, players, 5), {"n": 0})
