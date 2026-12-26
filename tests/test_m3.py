import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.m3_candidates import restore
from scripts.m3_eval import metrics
from scripts.m3_track import export, load_inputs, path, positions


class BallTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a = np.zeros((16, 2, 2))
        self.a[:, 0, 0] = 100 + np.arange(16) * 3
        self.a[:, 0, 1] = 500
        self.a[:, 1] = [2000, 700]
        self.s = np.full((16, 2), -999.0)
        self.s[:, 0] = 90

    def test_gap_stays_blank(self):
        self.s[6:8] = -999
        idx = path(self.a, self.s)
        self.assertEqual(idx.tolist(), [0] * 6 + [-1, -1] + [0] * 8)
        self.assertTrue(np.isnan(positions(self.a, idx)[6:8]).all())

    def test_isolated_false_positive(self):
        self.s[7, 1] = 200
        self.assertTrue((path(self.a, self.s) == 0).all())

    def test_no_detection(self):
        self.assertTrue((path(self.a, self.s * 0 - 999) == -1).all())

    def test_restart_after_long_gap(self):
        self.s[5:11] = -999
        self.s[11:] = [-999, 90]
        self.assertEqual(path(self.a, self.s).tolist(), [0] * 5 + [-1] * 6 + [1] * 5)

    def test_csv_and_clock(self):
        f = self.root / "track.csv"
        self.s[5] = -999
        idx = path(self.a, self.s)
        export(f, self.a, self.s, idx)
        with f.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 16)
        self.assertEqual(
            [rows[5][k] for k in ["state", "x_px", "y_px", "score_raw"]],
            ["unresolved", "", "", ""],
        )
        self.assertEqual(
            [rows[-1][k] for k in ["pts", "ms", "time_base"]],
            ["54000", "600", "1/90000"],
        )
        with self.assertRaises(FileExistsError):
            export(f, self.a, self.s, idx)

    def test_metrics_inclusive(self):
        xy = np.array([[4.0, 0], [5, 0], [np.nan, np.nan]])
        labels = np.array([[i, 0, 0, 4] for i in range(3)])
        self.assertEqual(
            metrics(xy, labels),
            {"hits": 1, "missed_location": 1, "abstained": 1, "emitted_total": 2},
        )

    def test_mismatched_people(self):
        f = self.root / "tracks.jsonl"
        f.write_text("{}")
        with self.assertRaises(ValueError):
            load_inputs(self.root, f)

    def test_checkpoint(self):
        f = self.root / "resume.npy"
        buf = np.zeros((1000, 2, 2), np.float32)
        self.assertEqual(restore(f, buf), 0)
        np.save(f, np.ones_like(buf[:500]))
        self.assertEqual(restore(f, buf), 500)
        self.assertTrue((buf[:500] == 1).all() and (buf[500:] == 0).all())
        for bad in [buf[:499], buf[:500, :, :1], buf.astype("float64"), buf + np.nan]:
            np.save(f, bad)
            with self.assertRaises(ValueError):
                restore(f, buf)

    def test_join_rejects_duplicate_and_false_gap(self):
        from scripts.m3_clock import audit

        f = self.root / "full.csv"
        arr = np.zeros((6000, 1, 2))
        export(f, arr, arr[:, :, 0], np.full(6000, -1, int))
        clock = Path("docs/m25-clock.json")
        self.assertEqual(audit(f, clock)["unresolved"], 6000)
        rows = f.read_text().splitlines()
        for bad in [rows[1], rows[2].replace("unresolved,,,", "unresolved,12,,")]:
            f.write_text("\n".join(rows[:2] + [bad] + rows[3:]))
            with self.assertRaises(ValueError):
                audit(f, clock)
