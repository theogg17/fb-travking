import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import m35_track as tr
from scripts.m35_extract import peaks
from scripts.m35_model import examples
from scripts.m35_report import groups, hits


class TestBall35(unittest.TestCase):
    def test_fixed_peak(self):
        y = np.zeros((90, 100), np.uint8)
        y[40:45, 42:47] = 210
        a, _, _ = peaks(y, np.full_like(y, 255), y, 114)
        self.assertLess(np.linalg.norm(a[0, :2] - [44, 156]), 3)

    def test_no_recursive_drift(self):
        xy = np.column_stack((50 + np.arange(20) * 4, np.full(20, 80))).astype(float)
        obs = xy.copy()
        obs[4:] = np.nan
        out = tr.local(obs, xy[:, None])
        np.testing.assert_equal(out[:8], xy[:8])
        self.assertTrue(np.isnan(out[8:]).all())
        np.testing.assert_equal(tr.local(obs, np.zeros((20, 1, 2))), obs)
        np.testing.assert_equal(tr.local(obs[::-1], xy[::-1, None])[::-1], out)

    def test_gap(self):
        x = np.array([[15.0, 20.0], [np.nan, np.nan], [25.0, 20.0]])
        pool = np.array([[[80, 90]], [[20, 21]], [[80, 90]]])
        np.testing.assert_equal(tr.local(x, pool)[1], [20, 21])
        np.testing.assert_equal(tr.fill(x, np.zeros_like(x))[[0, 2]], x[[0, 2]])

    def test_static_requires_support(self):
        x = np.full((400, 2), np.nan)
        pool = np.zeros((400, 2, 2))
        pool[110:230, 0] = [125, 200]
        np.testing.assert_equal(tr.stationary(x, pool), x)
        x[240:245] = [145, 199]
        np.testing.assert_equal(tr.stationary(x, pool)[110:230], pool[110:230, 0])
        pool[110:230, 1] = [133, 211]
        np.testing.assert_equal(tr.stationary(x, pool), x)
        pool[:, 1] = [155, 218]
        self.assertTrue(np.isnan(tr.stationary(x, pool)[:110]).all())

    def test_holdout(self):
        rows = groups("132877")[0]
        self.assertEqual(sum(r["state"] == "visible" for r in rows), 99)
        self.assertEqual(hits(rows, np.zeros((5958, 2, 2))), 0)
        with self.assertRaises(ValueError):
            examples("132877", Path("docs/m35-anchors.json"))

    def test_clock_and_missing(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tr, "ROOT", Path(d)):
            track = np.full((5958, 2), np.nan)
            with tr.export("132877", track, [""] * 5958).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(int(rows[-1]["pts"]), 151200 + 5957 * 3600)
            self.assertEqual(rows[0]["x_px"], "")
            with self.assertRaises(ValueError):
                tr.export("132877", track[:-1], [""] * 5958)
