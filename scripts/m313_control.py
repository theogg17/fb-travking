"""Score frozen exports on three non-overlapping additional intervals."""

import csv
import json

import numpy as np

from scripts.m312_score import box, digest, longest, point, rows, write
from scripts.m313_eval import metrics
from scripts.m313_native import EXTRA, PROJECT, ROOT


def score(m):
    with (PROJECT / "data/m313" / f"{m}.csv").open() as f:
        team, player, attr, idx, *ref = csv.reader(f)
    if not (
        team[-4:] == player[-4:] == ["BALL"] * 4
        and attr[-4:] == ["bb_height", "bb_left", "bb_top", "bb_width"]
        and idx[0] == "frame"
        and len(ref) == 750
    ):
        raise ValueError(m)
    pred = rows(ROOT / f"M313_{m}.csv")
    for i, (r, t) in enumerate(zip(pred, ref, strict=True)):
        if (int(t[0]), int(r["frame"]), int(r["ms"])) != (i + 1, i, i * 40):
            raise ValueError("clock")
        g, d = box(*map(float, t[-4:]))
        g[1] -= 224
        x, y = (g + 0.5) * [6500 / 4096, 1000 / 630] - 0.5

        def distance(prefix, r=r, g=g, d=d):
            p = point(r, prefix)
            if np.isnan(p).all():
                return np.nan
            if not np.isfinite(p).all():
                raise ValueError("partial")
            return np.linalg.norm((p + 0.5) * [4096 / 6500, 0.63] - 0.5 - g) / d

        err = distance("")
        est = distance("estimated_")
        if np.isfinite([err, est]).all():
            raise ValueError("mixed evidence")
        yield {
            "clip": m,
            "frame": i,
            "x": x,
            "y": y,
            "diameter": d,
            "new": "empty" if np.isnan(err) else "hit" if err <= 1 else "wrong",
            "error": err,
            "estimated_error": est,
        }


def run():
    for name in ["m313.sha256", "m313-predictions.sha256"]:
        for line in (PROJECT / "docs" / name).read_text().splitlines():
            sha, p = line.split()
            if digest(PROJECT / p) != sha:
                raise ValueError(p)
    data = []
    report = {}
    for m in EXTRA:
        block = list(score(m))
        data.extend(block)
        report[m] = {
            "longest_wrong": longest([r["new"] for r in block], "wrong"),
            "longest_empty": longest([r["new"] for r in block], "empty"),
        }
    report["total"] = {}
    for m, out in report.items():
        a = [r for r in data if m == "total" or r["clip"] == m]
        small = np.array([r["diameter"] < 6 for r in a])
        out["small_frames"] = int(small.sum())
        for key in ["error", "estimated_error"]:
            out[key] = metrics(np.array([r[key] for r in a]), small)
    print(report)
    (ROOT / "control.json").write_text(json.dumps(report, indent=2) + "\n")
    write(ROOT / "control.csv", data)


if __name__ == "__main__":
    run()
