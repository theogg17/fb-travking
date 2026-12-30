import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.m316_extract import CHECK, DEV, candidates
from scripts.m316_predict import m2
from scripts.m316_sky import airborne
from scripts.m316_track import bridge, cleanup, merge, stopped


class TestPanorama(unittest.TestCase):
    def test_windows(self):
        starts = sorted(DEV + CHECK)
        self.assertTrue(all(b - a >= 750 for a, b in itertools.pairwise(starts)))

    def test_blank(self):
        a = np.zeros((160, 256), dtype="uint8")
        self.assertFalse(candidates(a, a).any())

    def test_arc(self):
        f = np.zeros((35, 4, 4), dtype="f")
        t = np.arange(35) - 17
        f[:, 0] = np.c_[200 + 8 * t, 300 + 0.38 * t * t, np.full((35, 2), 140)]
        p = airborne(f)
        self.assertGreater(sum(v is not None for v in p), 15)
        f[:, 0, 1] = 200
        self.assertFalse(any(airborne(f)))

    def test_stationary_distractor(self):
        p = [(np.array([34.0, 50.0]), "slow") for i in range(48)]
        self.assertFalse(any(cleanup(p)))

    def test_stopped(self):
        a = np.full((100, 32, 5), np.nan)
        a[:, 0] = [35, 52, 25, 0, 0]
        p = [None] * 100
        p[4] = (np.array([34.0, 50.0]), "slow")
        f = np.zeros((100, 1, 13))
        f[5:14, 0, [0, 1, 2, 7, 10]] = [34, 50, 7, 160, 0.95]
        self.assertEqual(stopped(p, f, a)[10][1], "stop")
        self.assertIsNone(stopped(p, f, a)[14])

    def test_conflicting_anchor(self):
        b = [
            {"source_frame": 0, "x_px": "20.0", "y_px": "10.0"},
            {"source_frame": 1, "x_px": "", "y_px": ""},
        ]
        p = [(np.array([400, 300]), "motion")] * 2
        out = merge(b, p)
        self.assertEqual(out[0]["x_px"], 20)
        self.assertEqual(out[1]["state"], "unresolved")

    def test_estimates(self):
        def sample(gap):
            return [
                {
                    "state": "unresolved" if 3 <= i < 3 + gap else "observed",
                    "x_px": i * 2,
                    "y_px": 30,
                }
                for i in range(11)
            ]

        data = sample(3)
        self.assertEqual(bridge(data)[4]["state"], "estimated")
        self.assertEqual(data[4]["state"], "unresolved")
        self.assertEqual(bridge(sample(4))[4]["state"], "unresolved")
        data[6]["x_px"] = 80
        self.assertEqual(bridge(data)[4]["state"], "unresolved")

    def test_tracks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.jsonl"
            a = [
                {
                    "frame": i,
                    "pts": 3600 * i + 89100,
                    "time_base": "1/90000",
                    "detections": [
                        {"role": "player", "track_id": 1, "xyxy_px": [i, 20, i + 6, 50]}
                    ],
                }
                for i in range(13)
            ]

            def save():
                p.write_text("\n".join(map(json.dumps, a)))

            save()
            np.testing.assert_allclose(m2(p, 0, 13)[12, 0], [15, 50, 30, 1, 0])
            a[4]["pts"] += 3600
            save()
            with self.assertRaises(ValueError):
                m2(p, 0, 13)
