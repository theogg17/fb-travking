import unittest
from pathlib import Path

import numpy as np

from scripts.m310_report import (
    MATCHES,
    classify,
    detail,
    digest,
    episodes,
    metrics,
    native,
    reference,
    window,
)


class HoldoutTest(unittest.TestCase):
    def test_grid(self):
        for line in Path("docs/m310.sha256").read_text().splitlines():
            sha, p = line.split()
            self.assertEqual(digest(Path(p)), sha)
        grid = [r for m in MATCHES for r in reference(m)]
        self.assertEqual(len(grid), 660)
        self.assertEqual(sum(r["state"] == "visible" for r in grid), 208)
        for m, n in zip(MATCHES, [0, 42, 46], strict=True):
            extra = reference(m, True)
            self.assertEqual(len(extra), n)
            if n:
                self.assertEqual(
                    [int(r["frame"]) for r in extra],
                    list(range(int(extra[0]["frame"]), int(extra[-1]["frame"]) + 1)),
                )

    def test_empty_and_ambiguous(self):
        r = reference("118578")[0]
        xy = np.array([int(r["x_px"]), int(r["y_px"])])
        self.assertEqual(classify(r, xy + [11, 0]), "hit")
        self.assertEqual(classify(r, xy + [11, 1]), "wrong")
        with self.assertRaises(ValueError):
            classify(r, np.array([np.nan, 1]))
        tracks = {"m39": np.full((220, 2), np.nan)}
        estimates = tracks["m39"].copy()
        estimates[int(r["frame"])] = xy
        result = detail(
            [r, {**r, "state": "uncertain"}, {**r, "state": "occluded"}],
            tracks,
            estimates,
            {"ground": estimates[:, None, :]},
        )
        self.assertEqual(
            metrics(result, "m39"), {"hits": 0, "wrong": 0, "empty": 1, "visible": 1}
        )
        self.assertEqual(result[0]["estimate"], "hit")
        self.assertEqual([x["near"] for x in result], [1, 0, 0])

    def test_recovery(self):
        records = [
            {"frame": t, "m39": k}
            for t, k in enumerate(
                ("wrong", "wrong", "empty", "hit", "wrong", "uncertain", "hit", "wrong")
            )
        ]
        self.assertEqual(
            episodes(records),
            [
                {"start": 0, "wrong_ms": 80, "to_hit_ms": 120},
                {"start": 4, "wrong_ms": 40, "to_hit_ms": None},
                {"start": 7, "wrong_ms": 40, "to_hit_ms": None},
            ],
        )
        with self.assertRaises(ValueError):
            window([{**r, "match": "a", "window": 1} for r in records[::2]])

    def test_native(self):
        p = np.array([2047.5, 539.5])
        np.testing.assert_allclose(native("132831", p), [1919.5, 751.5])
        np.testing.assert_equal(native("128058", p), p)
        for x in [669, 3426]:
            self.assertTrue(np.isnan(native("132831", np.array([x, 0]))).all())
        for x in [670, 3425]:
            self.assertTrue(np.isfinite(native("132831", np.array([x, 0]))).all())

    def test_reappearance(self):
        from scripts.m310_report import reappearance

        seq = [
            {"m39": s, "frame": t}
            for t, s in enumerate(("occluded", "uncertain", "empty", "wrong", "hit"))
        ]
        self.assertTrue(reappearance(seq[:-1])["censored"])
        self.assertIsNone(reappearance(seq[:-1])["hit_delay_ms"])
        self.assertEqual(reappearance(seq)["hit_delay_ms"], 80)
        self.assertEqual(reappearance(seq)["first_visible"], 2)
        self.assertEqual(reappearance(seq[1:]), None)

    def test_annotation_limits(self):
        from scripts.m310_review import validate

        r = {
            **reference("132831")[0],
            "comparison_seen": "0",
            "state": "visible",
            "x_px": "670",
            "y_px": "400",
            "diameter_px": "7",
        }
        self.assertEqual(validate(r), ("132831", 145))
        for field, value in [
            ("x_px", "669"),
            ("diameter_px", "nan"),
            ("frame", "146"),
            ("comparison_seen", "2"),
            ("state", "occluded"),
        ]:
            with self.assertRaises(ValueError):
                validate({**r, field: value})
