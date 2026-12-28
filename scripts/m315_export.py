"""Export observations. Optional drone boundary warnings never overwrite the model."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from scripts.m314_score import rows, write
from scripts.m315_freeze import selected
from scripts.m315_model import OUT, PANO, TEST, TRAIN


def outside(pt, quad, margin):
    poly = np.asarray(quad, dtype=np.float32)
    if (
        poly.shape != (4, 2)
        or not np.isfinite(poly).all()
        or not cv2.isContourConvex(poly)
        or not np.isfinite(margin)
        or margin < 0
    ):
        raise ValueError("calibration")
    return cv2.pointPolygonTest(poly, pt, True) < -margin


def export(m, quad=None):
    if quad is not None and not m.startswith("D_"):
        raise ValueError("overhead view only")
    arm = selected(m)
    out = []
    for r in rows(OUT / f"pred-{m}.csv"):
        x, y = r[arm + "_x"], r[arm + "_y"]
        state = "observed" if x else "unresolved"
        flag = "unchecked"
        if x and quad is not None:
            flag = (
                "review" if outside((float(x), float(y)), quad, 30) else "within_margin"
            )
        out.append(
            {
                "clip": m,
                "frame": r["frame"],
                "source_frame": r["source_frame"],
                "ms": int(r["frame"]) * 40,
                "arm": arm,
                "state": state,
                "x_px": x,
                "y_px": y,
                "boundary": flag,
            }
        )
    return out


def run():
    quads = json.loads(Path("docs/m315-drone.json").read_text())
    all_rows = []
    flags = Counter()
    ref = {(r["clip"], r["frame"]): r["selected"] for r in rows(OUT / "test.csv")}
    for m in TRAIN + PANO + TEST:
        for r in export(m, quads.get(m)):
            all_rows.append(r)
            if r["boundary"] == "review":
                flags[ref.get((m, r["frame"]), "unrated")] += 1
    write(OUT / "observations.csv", all_rows)
    print(flags)
    Path("docs/m315-flags.json").write_text(json.dumps(dict(flags), indent=2) + "\n")


if __name__ == "__main__":
    run()
