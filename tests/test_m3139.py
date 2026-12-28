import unittest

import numpy as np

from scripts.m3139 import choose, context, guard, linked, predict


class TestRestarts(unittest.TestCase):
    def test_corner_requires_box(self):
        crowd = [[4250 + i * 15, 560 + i % 3 * 8] for i in range(8)]
        self.assertEqual(context((4122, 502), crowd), "corner")
        self.assertNotEqual(
            context((4122, 502), [[3300 + 30 * i, 550] for i in range(10)]), "corner"
        )
        self.assertEqual(context((4122, 502), []), "unknown")

    def test_goal_kick_requires_clearance(self):
        a = [[2600, 550]] + [[3400 + i * 50, 550] for i in range(8)]
        self.assertEqual(context((2570, 550), a), "goal_kick")
        self.assertNotEqual(
            context((2570, 550), a + [[2600 + i * 12, 550] for i in range(6)]),
            "goal_kick",
        )

    def test_wall(self):
        a = [[3000, 550], [2840, 552], [2850, 557]] + [
            [3600 + i * 40, 565] for i in range(6)
        ]
        self.assertEqual(context((3000, 550), a), "free_kick")
        self.assertNotEqual(context((3000, 550), a[2:]), "free_kick")

    def test_direction(self):
        p = np.full((30, 2), np.nan)
        p[10:13] = [[30, 0], [34, 0], [38, 0]]
        self.assertTrue(linked(p, 0, [0, 0], 1))
        self.assertFalse(linked(p, 0, [30, 20], 1))

    def test_no_evidence_or_tie(self):
        self.assertIsNone(choose([], "context"))
        self.assertIsNone(
            choose([(12, "corner", 4100, 510), (12, "corner", 4150, 510)], "context")
        )
        self.assertEqual(
            guard({5: (12, "corner", 4150, 510)}, np.full((60, 2), np.nan), "context"),
            {},
        )

    def test_never_replace_and_distinguish_estimates(self):
        data = [[(12, "corner", 4121, 502)]] * 12
        b = [
            {"frame": i, "x_px": "", "y_px": "", "state": "unresolved"}
            for i in range(60)
        ]
        b[22].update(x_px=4120, y_px=502, state="visual")
        a = predict(data, b, "context")
        self.assertEqual(a[22]["x_px"], 4120)
        self.assertEqual(a[21]["state"], "unresolved")
        self.assertEqual(a[5]["state"], "visual")
        self.assertEqual(a[6]["state"], "estimated")
        self.assertEqual(a[6]["projection"], "blocked")
        with self.assertRaises(ValueError):
            predict(data[1:], b, "context")


class TestRelease(unittest.TestCase):
    def test_flight_conflict(self):
        data = [[(15, "corner", 4121, 502)]] * 20
        base = [
            {"frame": i, "x_px": "", "y_px": "", "state": "unresolved"}
            for i in range(100)
        ]
        base[40].update(x_px=4110, y_px=384, state="visual")
        result = predict(data, base, "context")
        self.assertEqual(result[40]["y_px"], 384)
        self.assertEqual(result[45]["state"], "unresolved")

    def test_goal_object_without_anchor(self):
        data = [[(15, "goal_kick", 2570, 531)]] * 25
        base = [
            {"frame": i, "x_px": "", "y_px": "", "state": "unresolved"}
            for i in range(125)
        ]
        self.assertTrue(
            all(r["state"] == "unresolved" for r in predict(data, base, "context"))
        )
