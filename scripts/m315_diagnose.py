"""Post-freeze breakdown of panorama losses. Never used for training."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.m314_score import classify
from scripts.m315_model import OUT, PANO, rows, source, write


def losses(m, ledger):
    f = np.load(OUT / f"{m}.npz")["features"]
    with np.load(OUT / f"scores-{m}.npz") as z:
        q = 0.75 * z["motion"].astype(float) + 0.25 * z["vis"]
    ctx = np.load(OUT / f"aux-{m}.npz")["ctx"]
    s = np.where(q >= 0.065, np.clip(q + 0.6 * ctx, 0, 1), 0)
    xy = source(m, f[:, :, :2])
    for r in ledger:
        if r["clip"] != m:
            continue
        i = int(r["frame"])
        d = float(r["diameter"])
        ix = np.flatnonzero(
            (np.linalg.norm(xy[i] - [float(r["x"]), float(r["y"])], axis=1) <= d)
            & (f[i, :, 0] > 0)
        )
        reason = "no_peak"
        peak = rank = contrast = radius = ""
        if len(ix):
            j = ix[s[i, ix].argmax()]
            peak = float(s[i, j])
            rank = int(np.argmax(np.argsort(-s[i], kind="stable") == j)) + 1
            c = f[i, j, 7:13]
            contrast = float(c.max())
            radius = (
                [2, 3, 4, 5, 7, 9][np.argmax(c >= max(5, contrast) * 0.72)]
                if contrast > 5
                else ""
            )
            if r["selected"] == "hit":
                reason = "hit"
            elif peak < 0.055:
                reason = "score"
            elif rank > 16:
                reason = "rank"
            elif r["context"] == "hit":
                reason = "consensus"
            else:
                reason = "path"
        yield {
            "clip": m,
            "frame": i,
            "sample": r["sample"],
            "diameter": d,
            "peak": peak,
            "rank": rank,
            "contrast": contrast,
            "radius": radius,
            "reason": reason,
        }


def run():
    ledger = rows(OUT / "dev.csv") + rows(OUT / "test.csv")
    out = [r for m in PANO + [v + "-90" for v in PANO] for r in losses(m, ledger)]
    write(OUT / "diagnostics.csv", out)


def compare():
    a = defaultdict(Counter)
    for r in rows(OUT / "diagnostics.csv"):
        a[r["sample"]][r["reason"]] += 1
    ledger = rows(OUT / "dev.csv") + rows(OUT / "test.csv")
    for m in PANO:
        for t in (750, 2250):
            native = rows(OUT / f"native-{m}-{t}.csv")
            if len(native) != 750:
                raise ValueError("length")
            for r in ledger:
                if r["clip"] != m + ("-90" if t == 2250 else ""):
                    continue
                b = native[int(r["frame"])]
                if int(b["source_frame"]) != int(r["source_frame"]):
                    raise ValueError("alignment")
                xy = np.array([float(b[c + "_px"] or "nan") for c in "xy"])
                result = classify(
                    xy,
                    (float(r["x"]), float(r["y"]), float(r["diameter"]), r["sample"]),
                )[0]
                a["native_" + r["sample"]][result] += 1
    print(dict(a))
    Path("docs/m315-diagnostics.json").write_text(json.dumps(a, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--extract" in sys.argv:
        run()
    compare()
